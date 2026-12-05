"""STAGE B of Table 5 -- read the regenerated audio with PaSST and with CLAP.

Decodes the token sequences `factual_gen` stored and reads every arm against the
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

    python -m pa_t2a.exp.regeneration.factual_eval --dataset clotho --chunk 0 --nchunk 8 \
        --dir datasets/factual_clotho
    python -m pa_t2a.exp.regeneration.factual_eval --dataset clotho --merge \
        --dir datasets/factual_clotho --out data/scores/factual_clotho.json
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunk", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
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
    blobs = sorted(glob.glob(os.path.join(d, "*.pt")),
                   key=lambda p: int(os.path.basename(p)[:-3]))[args.chunk::args.nchunk]
    out = os.path.join(d, f"eval_{args.dataset}_c{args.chunk}of{args.nchunk}.json")
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {r["index"] for r in rows}
    for path in blobs:
        blob = torch.load(path, map_location="cpu", weights_only=False)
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
