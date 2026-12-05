"""STAGE A of Table 5 -- regenerate under each method's factual and counterfactual mask.

AudioGenX is the only method that produces a mask size. Its size for a prompt is
the mean of its soft mask, so the number of tokens it covers is

    k = round(mean(mask) * J)          J prompt tokens, EOS included

(median 0.43 / 6 tokens on AudioCaps, 0.46 / 7 on Clotho). Every method gets
that same k, over its own ranking of the word tokens:

    counterfactual mask   the k word tokens the method scores highest are removed
    factual mask          only those k tokens remain; the other word tokens are removed

EOS is never removed. The removal is the generation path's own `text_mask`, the
post-softmax multiply AudioGenX uses. Every mask is generated under the same five
seeds, so two arms differ by their mask and nothing else. The unmasked prompt is
generated under those five seeds too -- the reference the change is read against
-- and once more under five other seeds, the "Seeds only" floor.

The same masks are also read here on the model's own likelihood, so that the
change between the two axes can be located one factor at a time:

    lik_row     row deletion,      fixed Z,        log p(Z|U) - log p(Z|U_v)
    lik_post    post-softmax mask, fixed Z,        the same under AudioGenX's operator
    regen_lik   post-softmax mask, regenerated Z', mean_s [log p(U_s|U) - log p(Z'_s|U)]

where U_s is the unmasked prompt's draw under seed s. STAGE B
(`factual_eval`) decodes the stored sequences and reads them with PaSST and CLAP.

The scores the methods rank by are read from `paths.SCORES`; the AudioGenX mask
from `--masks`, either the explainer's output directory or a packed `.npz`.
Resumable: captions already in the chunk's JSON are skipped.

    python -m pa_t2a.exp.regeneration.factual_gen --dataset clotho --chunk 0 --nchunk 32 \
        --masks data/masks/clotho.npz --outdir datasets/factual_clotho
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch

from pa_t2a import paths
from pa_t2a.corpus import CORPORA

#: stored method keys, in the order the arms are generated
METHODS = ("agx", "atman_nc", "phi", "atman", "chefer", "gradcam_e", "gradcam_a", "random")
HEAD_SPECIAL, TAIL_SPECIAL = 4, 2


def word_columns(caption, tokenizer):
    offs = tokenizer(caption, return_offsets_mapping=True)["offset_mapping"]
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", caption)]
    cols = [[i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a] for s, e in spans]
    return cols, len(offs)


def token_scores(ci, J, cols, mask, stored):
    """One score per word token (EOS excluded), for every method. phi is a word
    score, so each token of a word carries the word's phi."""
    words = sorted(c for col in cols for c in col)
    keep = np.ones(mask.shape[0], bool)
    keep[:HEAD_SPECIAL] = False
    keep[mask.shape[0] - TAIL_SPECIAL:] = False
    phi = np.zeros(J)
    for w, col in enumerate(cols):
        phi[col] = stored["phi"][ci][w]
    full = {"agx": mask[keep].mean(0),
            "phi": phi,
            "atman": np.asarray(stored["atman"][ci]["atman"], float),
            "atman_nc": np.asarray(stored["atman"][ci]["atman_nc"], float),
            "chefer": np.asarray(stored["chefer"][ci]["chefer"], float),
            "gradcam_a": np.asarray(stored["gradcam"][ci]["gradcam_a"], float),
            "gradcam_e": np.asarray(stored["gradcam"][ci]["gradcam_e"], float),
            "random": np.random.default_rng(ci).random(J)}
    return words, {m: v[words] for m, v in full.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=sorted(CORPORA))
    ap.add_argument("--masks", required=True,
                    help="AudioGenX masks: the explainer's <ds>_fast directory or a packed .npz")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1234)
    ap.add_argument("--seed-floor", type=int, default=4321)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunk", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from pa_t2a.adapters.audiogen import AudioGenAdapter
    from pa_t2a.model.likelihood import Likelihood
    from pa_t2a.model.operator import PostSoftmaxMask, RowDeletion
    from pa_t2a.predictors import ExplainerMask

    ds = args.dataset
    pairs_file, n = CORPORA[ds]
    data = os.path.join(paths.AUDIOGENX, "data", ds)
    captions = pd.read_csv(os.path.join(data, f"{ds}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data, "sequences.pt"), map_location="cpu")
    by_index = lambda f: {r["index"]: r for r in json.load(open(os.path.join(paths.SCORES, f)))}
    stored = {"phi": {i: r["d1"] for i, r in by_index(pairs_file).items()},
              "atman": by_index(f"atman_{ds}_{n}.json"),
              "chefer": by_index(f"chefer_{ds}_{n}.json"),
              "gradcam": by_index(f"gradcam_{ds}_{n}.json")}
    masks = ExplainerMask("audiogenx", os.path.join(paths.ROOT, args.masks))

    ad = AudioGenAdapter()
    ad.lm.eval()
    ad.lm.float()        # the likelihood is read in fp32; generation runs under its own autocast
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")
    f = Likelihood(ad)
    row_deletion, post_softmax = RowDeletion(), PostSoftmaxMask()

    @torch.no_grad()
    def generate(caption, m, seed):
        torch.manual_seed(seed)
        seq, _, _ = ad.explainer.generate_with_mask([caption] * args.seeds, mask=m)
        return seq

    outdir = os.path.join(paths.ROOT, args.outdir)
    os.makedirs(outdir, exist_ok=True)
    out_json = os.path.join(outdir, f"gen_{ds}_c{args.chunk}of{args.nchunk}.json")
    rows = json.load(open(out_json)) if os.path.exists(out_json) else []
    done = {r["index"] for r in rows}
    todo = [i for i in range(n)[args.chunk::args.nchunk] if i not in done]
    if args.limit:
        todo = todo[:args.limit]
    t0 = time.time()
    for ci in todo:
        if any(ci not in stored[k] for k in stored):
            continue
        caption = captions[ci]
        cols, J = word_columns(caption, tok)
        mask = masks.mask(ci)
        if mask.shape[1] != J or len(stored["phi"][ci]) != len(cols):
            continue
        k = int(round(mask.mean() * J))
        words, sc = token_scores(ci, J, cols, mask, stored)
        k = min(max(k, 1), len(words))

        instance = ad.prepare(caption, sequence=sequences[ci].unsqueeze(0))
        if int(instance.n_text) != J:
            continue
        base = f(instance)
        lik = lambda seq: np.array([f(ad.prepare(caption, sequence=s.unsqueeze(0))) for s in seq])
        unmasked = generate(caption, torch.ones(1, J, device=ad.device), args.seed0)
        lik_u = lik(unmasked)

        def read(seq, removed=None):
            out = {"regen_lik": float(np.mean(lik_u - lik(seq)))}
            if removed is not None:
                out["lik_row"] = f.removal_effect(instance, row_deletion, removed, base)
                out["lik_post"] = f.removal_effect(instance, post_softmax, removed, base)
            return out

        arms, cache, tokens, arm_keys = {}, {}, {}, {}
        for m in METHODS:
            order = np.argsort(-sc[m], kind="stable")
            top = sorted(words[i] for i in order[:k])
            for kind in ("F", "CF"):
                mm = torch.ones(1, J, device=ad.device)
                removed = top if kind == "CF" else [w for w in words if w not in top]
                mm[0, removed] = 0.0
                key = f"{kind}:{','.join(map(str, top))}"
                if key not in cache:
                    seq = generate(caption, mm, args.seed0)
                    cache[key] = read(seq, removed)
                    tokens[key] = seq.cpu().to(torch.int16)
                arms[f"{m}_{kind}"] = cache[key]
                arm_keys[f"{m}_{kind}"] = key
        floor = generate(caption, torch.ones(1, J, device=ad.device), args.seed_floor)
        arms["seeds_F"] = read(floor)
        arm_keys["seeds_F"] = "seeds"
        tokens["seeds"] = floor.cpu().to(torch.int16)
        tokens["unmasked"] = unmasked.cpu().to(torch.int16)

        torch.save({"index": ci, "J": J, "k": k, "tokens": tokens, "arm_keys": arm_keys},
                   os.path.join(outdir, f"{ci}.pt"))
        rows.append({"index": ci, "J": J, "k": k, "size": float(mask.mean()),
                     "f_full": base, "arms": arms})
        if len(rows) % 5 == 0 or ci == todo[-1]:
            json.dump(rows, open(out_json, "w"))
            print(f"  {len(rows)} captions, {len(cache)} distinct masks last, "
                  f"{time.time() - t0:.0f}s", flush=True)
    json.dump(rows, open(out_json, "w"))
    print(f"\nwrote {out_json}  captions={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
