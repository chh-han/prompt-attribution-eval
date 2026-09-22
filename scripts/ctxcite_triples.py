"""EXHAUSTIVE |v| = 3 -- the size our range claim skips over.

WHAT ITS PREDECESSOR FAILED TO RULE OUT
---------------------------------------
`ctxcite_pairs.py` stops at 2 and justifies it with `ctxcite_subsetsize.py`,
which sampled |v| in {1,2,4,8}: contamination (a subset that hurts MORE than
deleting the whole caption) is 1% at 2 and 12% at 4. **3 was never measured.**
So "we cut at 2" currently rests on interpolating across the one size where the
cut actually falls, and on a sampled instrument run on 20 long captions while
the exhaustive run uses the whole corpus. Two different holes.

This script closes both by enumerating EVERY triple:

  1. contamination at |v|=3, exact, on the same captions as the pairs run --
     and, because it also scores the empty caption, the exact rates at |v|=1
     and |v|=2 from the stored pairs file. One instrument, three sizes, full
     corpus. That is the range curve.

  2. the order-2 truncation residual. With D(v) = f(full) - f(v) the Moebius
     transform gives

         I2(j,k)   = D(jk) - D(j) - D(k)
         I3(j,k,l) = D(jkl) - D(jk) - D(jl) - D(kl) + D(j) + D(k) + D(l)

     and I3 is EXACTLY what the order-2 model misses on that triple:
     D(jkl) = [sum of D singles] + [sum of I2 pairs] + I3. So |I3| vs |I2| vs
     |phi| answers "does stopping at 2 throw away a term that matters", which
     is a different question from contamination and could have gone the other
     way.

REUSED, NOT RECOMPUTED
----------------------
D(j) and D(j,k) come from `results/scores/ctxpairs_*_fp32.json` -- the same fp32
run. f(full) and every D(j) are recomputed anyway and checked against the stored
values; the max deviation is printed and a deviation above --tol is a hard
failure, because a silent mismatch would corrupt I3 while leaving it plausible.

COST: 2 + L + C(L,3) forwards per caption (~279k over AudioCaps 1000, ~245k over
Clotho 1045). Chunk with --chunk/--nchunk, which strides by caption so the
chunks balance despite C(L,3) growing as L^3.

    DATASET=test PAIRS=ctxpairs_test_1000_fp32.json sbatch --array=0-7 \
        scripts/ctxcite_triples.py --chunk C --nchunk 8
"""

import argparse
import contextlib
import itertools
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
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--pairs", required=True,
                    help="stored exhaustive |v|<=2 json; supplies D(j), D(j,k)")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunk", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="max allowed |recomputed - stored| on f_full and D(j)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")
    stored = {r["index"]: r for r in json.load(open(args.pairs))}
    print(f"pairs file: {len(stored)} captions", flush=True)

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    if args.fp32:
        ad.lm.float()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")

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
    dev_f0, dev_d1 = 0.0, 0.0
    todo = [ci for ci in range(min(args.limit, len(captions)))
            if ci % args.nchunk == args.chunk and ci in stored]
    print(f"chunk {args.chunk}/{args.nchunk}: {len(todo)} captions", flush=True)

    for ci in todo:
        cap = captions[ci]
        st = stored[ci]
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap)]
        L = len(spans)
        if L < 3 or L != st["L"]:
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
        # TWO references, because "removing everything" is operator-dependent and
        # the two disagree. d_all drops every word ROW (arm B, the same operator
        # every D(v) here uses, leaving </s>); d_empty RE-ENCODES the empty string
        # (arm A, what ctxcite_subsetsize.py used). Contamination is reported
        # against both -- picking one silently would make the range claim rest on
        # an operator choice nobody stated.
        d_all = f0 - score(inst, drop_rows(inst.cond_tensors,
                                           [i for c in cols for i in c]))
        emp = ad.prepare("", sequence=sequences[ci])
        d_empty = f0 - score(emp, emp.cond_tensors)
        d1 = [f0 - score(inst, drop_rows(inst.cond_tensors, cols[j])) for j in range(L)]

        dev_f0 = max(dev_f0, abs(f0 - st["f_full"]))
        dev_d1 = max(dev_d1, float(np.abs(np.asarray(d1) - np.asarray(st["d1"])).max()))
        if dev_f0 > args.tol or dev_d1 > args.tol:
            print(f"FAIL: recomputation drifted from {args.pairs} at caption {ci}: "
                  f"f_full {dev_f0:.2e}, D(j) {dev_d1:.2e} > tol {args.tol:.0e}")
            return 1

        d2 = {(p[0], p[1]): p[2] for p in st["pairs"]}
        triples = []
        for j, k, l in itertools.combinations(range(L), 3):
            d3 = f0 - score(inst, drop_rows(inst.cond_tensors,
                                            cols[j] + cols[k] + cols[l]))
            i3 = (d3 - d2[(j, k)] - d2[(j, l)] - d2[(k, l)]
                  + d1[j] + d1[k] + d1[l])
            triples.append([j, k, l, d3, i3])

        rows.append({"index": ci, "caption": cap, "L": L, "f_full": f0,
                     "d_all": d_all, "d_empty": d_empty, "d1": d1,
                     "triples": triples})
        if len(rows) < 3 or len(rows) % 10 == 0:
            I3 = np.array([t[4] for t in triples])
            D3 = np.array([t[3] for t in triples])
            print(f"  [{ci}] L={L} triples={len(triples)} {time.time() - t_c:5.1f}s  "
                  f"median|I3|={np.median(np.abs(I3)):.5f}  "
                  f"contam={100 * (D3 > d_all).mean():.0f}%  "
                  f"[{time.time() - t0:.0f}s total]", flush=True)
        if args.out and len(rows) % 10 == 0:
            json.dump(rows, open(args.out, "w"))

    if not rows:
        print("no rows")
        return 1

    I3 = np.concatenate([[t[4] for t in r["triples"]] for r in rows])
    D3 = np.concatenate([[t[3] for t in r["triples"]] for r in rows])
    DA = np.concatenate([np.full(len(r["triples"]), r["d_all"]) for r in rows])
    DE = np.concatenate([np.full(len(r["triples"]), r["d_empty"]) for r in rows])
    D1 = np.concatenate([np.asarray(r["d1"], float) for r in rows])
    print(f"\n{'=' * 76}\nEXACT |v|=3   captions={len(rows)} (skipped {skipped})  "
          f"triples={len(I3)}")
    print(f"  median |phi|                    = {np.median(np.abs(D1)):.5f}")
    print(f"  median |I3|                     = {np.median(np.abs(I3)):.5f}")
    print(f"  contamination vs arm-B all-rows = {100 * (D3 > DA).mean():.2f}%")
    print(f"  contamination vs arm-A empty    = {100 * (D3 > DE).mean():.2f}%")
    print(f"  (|v|=1,2 and the R^2 ladder: ctxcite_triples_analyze.py)")

    if args.out:
        json.dump(rows, open(args.out, "w"))
        print(f"wrote {args.out}   (f_full dev {dev_f0:.2e}, D(j) dev {dev_d1:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
