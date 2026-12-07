"""STAGE B of Table 5 -- read the regenerated audio with PaSST and with CLAP.

Decodes the token sequences `generate` stored and reads every arm against the
unmasked prompt generated under the same five seeds, U_1..U_5:

    Fid     = q_y(U) - mean_s q_y(Z'_s)                  q(U) = mean_t q(U_t), y = argmax q(U)
    KL      = mean_s KL( q(Z'_s) || q(U) )               per seed, averaged after
    ED      = 1 - cos( psi(U), mean_s psi(Z'_s) )        psi(U) = mean_t psi(U_t)
    ED_clap = the same with CLAP's audio embedding

q and psi are PaSST's 527 class probabilities and embedding, the classifier the
paper and AudioGenX use. CLAP's audio encoder is trained against free text rather
than AudioSet labels, so it reads the same audio through a second representation.
"Seeds only" is the unmasked prompt under five other seeds against U.

Runs in the audiocraft environment, which decodes the sequences; its lock carries
hear21passt, and CLAP comes with its transformers. With `--merge`, the chunk files
of both stages are joined into the one per-caption file the table reads.

    python -m pa_t2a.exp.regeneration.read --dataset clotho --chunk 0 --nchunk 8 \
        --dir work/regeneration_clotho
    python -m pa_t2a.exp.regeneration.read --dataset clotho --merge \
        --dir work/regeneration_clotho --out data/paper/scores/regeneration_clotho.json

`--packed data/paper/tokens` reads the sequences shipped in the repository instead of a
`generate` directory, so the readout can be redone from a clone alone.
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

from pa_t2a import paths

GEN_SR, PASST_SR, CLAP_SR = 16000, 32000, 48000
CLAP = "laion/clap-htsat-unfused"


def merge(args) -> int:
    d = os.path.join(paths.ROOT, args.dir)
    gen = {r["index"]: r for f in glob.glob(os.path.join(d, f"gen_{args.dataset}_c*.json"))
           for r in json.load(open(f))}
    ev = {r["index"]: r for f in glob.glob(os.path.join(d, f"eval_{args.dataset}_c*.json"))
          for r in json.load(open(f))}
    missing = sorted(set(gen) ^ set(ev))
    if missing:
        raise SystemExit(f"stage A and stage B disagree on {len(missing)} captions, "
                         f"e.g. {missing[:5]}; finish both before merging")
    rows = []
    for i in sorted(gen):
        g, e = gen[i], ev[i]
        arms = {a: {**g["arms"][a], **e["arms"][a]} for a in g["arms"]}
        rows.append({"index": i, "J": g["J"], "k": g["k"], "size": g["size"],
                     "f_full": g["f_full"], "arms": arms})
    out = os.path.join(paths.ROOT, args.out)
    json.dump(rows, open(out, "w"))
    print(f"wrote {out}  captions={len(rows)}")
    return 0


def captions(args):
    """One {index, J, k, tokens, arm_keys} per caption of this chunk, from generate's
    .pt files or from the packed copy in the repository."""
    if args.packed:
        root = os.path.join(paths.ROOT, args.packed)
        index = json.load(open(os.path.join(root, f"regeneration_{args.dataset}.json")))
        parts = [np.load(p) for p in sorted(glob.glob(
            os.path.join(root, f"regeneration_{args.dataset}_p*of*.npz")))]
        where = {name.split("/")[0]: z for z in parts for name in z.files}
        for i in sorted(index, key=int)[args.chunk::args.nchunk]:
            z = where[i]
            keys = [n.split("/", 1)[1] for n in z.files if n.split("/")[0] == i]
            yield {"index": int(i), **index[i],
                   "tokens": {k: torch.from_numpy(z[f"{i}/{k}"]) for k in keys}}
        return
    d = os.path.join(paths.ROOT, args.dir)
    for path in sorted(glob.glob(os.path.join(d, "*.pt")),
                       key=lambda p: int(os.path.basename(p)[:-3]))[args.chunk::args.nchunk]:
        yield torch.load(path, map_location="cpu", weights_only=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunk", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--packed", default=None,
                    help="read the sequences packed by pa_t2a.utils.prepare.tokens from this "
                         "directory instead of the .pt files in --dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.merge:
        return merge(args)

    import torchaudio
    from hear21passt.base import get_basic_model
    from transformers import ClapModel, ClapProcessor
    from pa_t2a.adapters.audiogen import AudioGenAdapter

    ad = AudioGenAdapter()
    ad.lm.eval()
    passt = get_basic_model(mode="all").to(ad.device).eval()
    clap = ClapModel.from_pretrained(CLAP).to(ad.device).eval()
    proc = ClapProcessor.from_pretrained(CLAP)

    @torch.no_grad()
    def read(seq):
        wav = ad.explainer.token_to_audio(seq.to(ad.device).long())
        out = passt(torchaudio.functional.resample(wav, GEN_SR, PASST_SR).squeeze(1)).float()
        w48 = torchaudio.functional.resample(wav, GEN_SR, CLAP_SR).squeeze(1).float().cpu()
        x = proc(audios=list(w48.numpy()), sampling_rate=CLAP_SR, return_tensors="pt")
        c = clap.get_audio_features(**{k: v.to(ad.device) for k, v in x.items()}).float()
        return (out[:, :527].softmax(-1).cpu().numpy(), out[:, 527:].cpu().numpy(),
                c.cpu().numpy())

    def cosd(a, b):
        return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def kl(p, q):
        p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
        return float((p * (np.log(p) - np.log(q))).sum())

    d = os.path.join(paths.ROOT, args.dir)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"eval_{args.dataset}_c{args.chunk}of{args.nchunk}.json")
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {r["index"] for r in rows}
    for blob in captions(args):
        if blob["index"] in done:
            continue
        q_u, e_u, c_u = read(blob["tokens"]["unmasked"])
        qu, eu, cu = q_u.mean(0), e_u.mean(0), c_u.mean(0)
        y = int(qu.argmax())
        per_key = {}
        for key, seq in blob["tokens"].items():
            if key == "unmasked":
                continue
            q, e, c = read(seq)
            per_key[key] = {"fid": float(qu[y] - q[:, y].mean()),
                            "kl": float(np.mean([kl(qs, qu) for qs in q])),
                            "ed": cosd(eu, e.mean(0)),
                            "ed_clap": cosd(cu, c.mean(0))}
        rows.append({"index": blob["index"],
                     "arms": {arm: per_key[key] for arm, key in blob["arm_keys"].items()}})
        if len(rows) % 10 == 0:
            json.dump(rows, open(out, "w"))
            print(f"  {len(rows)} captions", flush=True)
    json.dump(rows, open(out, "w"))
    print(f"\nwrote {out}  captions={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
