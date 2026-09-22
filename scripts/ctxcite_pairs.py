"""EXHAUSTIVE |v| <= 2: exact LOO and exact pairwise interactions.

THE CLAIM THIS SERVES
---------------------
Text-to-audio prompts are short enough that |v| <= 2 can be enumerated
COMPLETELY, so the resulting scores are not a surrogate fit (ContextCite's
LASSO), not a sample (Shapley estimators), and not a gradient approximation --
they are the quantity itself. Attribution methods can then be graded against a
ground truth rather than against each other.

    first order   phi(j)   = f(0) - f({j})                      [exact LOO]
    second order  I(j,k)   = d(j,k) - d(j) - d(k)
                           = f({j}) + f({k}) - f({j,k}) - f(0)

    I < 0  redundant   -- the two words carry the same information
    I > 0  complementary -- they only pay off together (`while`-`thunder`)
    I ~ 0  additive

WHY STOP AT 2  [REVISED 2026-08-08 -- the original reason was wrong]
-------------------------------------------------------------------
This used to read: "at |v|=4, 12% of random subsets already hurt MORE than
deleting the whole caption, and at |v|=8, 38% do". Both numbers came from
`ctxcite_subsetsize.py` on TWENTY captions. Re-run on 100 they are 6.9% and
29.8% (Clotho 3.6% / 21.5%) -- the |v|=4 figure was nearly double the truth.
Worse, |v|=3, the size the cut actually falls on, had never been measured at all.

`ctxcite_triples.py` enumerated it exhaustively (279,425 triples on AudioCaps,
245,334 on Clotho). There is NO cliff at 3: contamination goes 0.80% -> 1.11% ->
1.15% per subset. So the cut is not justified by a size-3 blow-up. Two other
things justify it, and they are what should be cited:

  1. Contamination tracks the removed FRACTION, not the count. By |v|/L it runs
     0.11% / 0.46% / 2.25% / 4.99% / 11.79% across the 0.1-wide bins, and the
     same |v|=3 is 11.3% at L in 3-7 but 0.4% at L >= 15. With median caption
     length 9 (AudioCaps) / 11 (Clotho) words, |v|=2 sits just under the 0.2
     boundary. Counting subsets works only because the captions are short.

  2. Order 2 has already absorbed the signal. Since D(jkl) = sum D(j) +
     sum I2(jk) + I3(jkl) exactly, I3 IS the truncation residual, and it is 2.4%
     / 3.8% of |phi|; the order-2 model reproduces triple removals at per-caption
     R^2 0.9898 / 0.9956. Order 3 costs 4.7x and buys ~1% of variance.

The cheap region is still the exact region -- for a different reason than stated.

COST: 1 + L + L(L-1)/2 forwards per caption, ~10 s at L=10 on a GH200.

    python scripts/ctxcite_pairs.py --dataset test --limit 1000 --fp32 \
        --out results/scores/ctxpairs_test_1000_fp32.json
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-words", type=int, default=0,
                    help="0 = no cap; a cap biases the corpus, so it is reported")
    ap.add_argument("--fp32", action="store_true",
                    help="run outside explainer.autocast in float32. The fp16 "
                         "numerical floor (batch-shape probe) is 3.1e-4 max / "
                         "4.2e-5 mean, which is the same order as |I| itself, so "
                         "any PER-PAIR additivity claim needs this on. Aggregates "
                         "over many pairs average the noise down and do not.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    if args.fp32:
        ad.lm.float()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")

    import contextlib

    def score(inst, cond):
        seq2 = torch.cat([inst.seq, inst.seq], dim=0)
        ctx = contextlib.nullcontext() if args.fp32 else ad.explainer.autocast
        with ctx:
            lg, _ = ad.lm(seq2, conditions=[], condition_tensors=cond, text_mask=None)
        c, u = lg.split(1, dim=0)
        lp = F.log_softmax((u + (c - u) * ad.cfg)[0].float(), dim=-1)
        S = lp.shape[1]
        t = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)
        return float(t[inst.valid[:, :S]].mean())

    def drop_rows(cond, idx):
        s = set(idx)
        return {k: (e[:, [i for i in range(e.shape[1]) if i not in s]],
                    m[:, [i for i in range(m.shape[1]) if i not in s]])
                for k, (e, m) in cond.items()}

    rows, skipped, t0 = [], 0, time.time()
    for ci in range(min(args.limit, len(captions))):
        cap = captions[ci]
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap)]
        L = len(spans)
        if L < 2 or (args.max_words and L > args.max_words):
            skipped += 1
            continue
        inst = ad.prepare(cap, sequence=sequences[ci])
        enc = tok(cap, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        if len(offs) != inst.cond_tensors["description"][0].shape[1]:
            skipped += 1
            continue
        cols = [[i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
                for s, e in spans]

        t_c = time.time()
        f0 = score(inst, inst.cond_tensors)
        d1 = [f0 - score(inst, drop_rows(inst.cond_tensors, cols[j])) for j in range(L)]
        pairs = []
        for j in range(L):
            for k in range(j + 1, L):
                d2 = f0 - score(inst, drop_rows(inst.cond_tensors, cols[j] + cols[k]))
                pairs.append([j, k, d2, d2 - d1[j] - d1[k]])       # d(j,k), I(j,k)

        rows.append({"index": ci, "caption": cap, "L": L, "f_full": f0,
                     "words": [cap[s:e] for s, e in spans],
                     "ntok": [len(c) for c in cols],
                     "d1": d1, "pairs": pairs})
        if ci < 3 or ci % 20 == 0:
            I = np.array([p[3] for p in pairs])
            print(f"  [{ci}] L={L} pairs={len(pairs)} {time.time() - t_c:5.1f}s  "
                  f"median|I|={np.median(np.abs(I)):.5f}  "
                  f"I>0 {100 * (I > 0).mean():.0f}%  "
                  f"[{time.time() - t0:.0f}s total]", flush=True)
        if args.out and len(rows) % 20 == 0:
            json.dump(rows, open(args.out, "w"))

    if not rows:
        print("no rows")
        return 1
    allI = np.concatenate([[p[3] for p in r["pairs"]] for r in rows])
    alld = np.concatenate([np.asarray(r["d1"], float) for r in rows])
    n_pairs = sum(len(r["pairs"]) for r in rows)
    print(f"\n{'=' * 76}\nEXACT |v|<=2   captions={len(rows)} (skipped {skipped})  "
          f"pairs={n_pairs}")
    print(f"  median |phi|          = {np.median(np.abs(alld)):.5f}")
    print(f"  median |I|            = {np.median(np.abs(allI)):.5f}")
    print(f"  median |I| / |phi|    = {np.median(np.abs(allI)) / np.median(np.abs(alld)):.3f}")
    print(f"  I > 0 (complementary) = {100 * (allI > 0).mean():.1f}%")
    print(f"  I < 0 (redundant)     = {100 * (allI < 0).mean():.1f}%")
    if args.out:
        json.dump(rows, open(args.out, "w"))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
