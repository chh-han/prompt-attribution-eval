"""Why the ground truth removes K/V rows (arm B) instead of re-encoding (arm A).

WHAT ITS PREDECESSOR FAILED TO RULE OUT
---------------------------------------
`loo_encoding_scheme.py` established THAT the two removal schemes disagree
(Spearman 0.577 / 0.578) but not WHY, and "arm A confounds the removed word with
the re-encoding of everything else" has so far been an architecture argument --
T5 is bidirectional, therefore deleting a word must move its neighbours -- with
no number attached. An argument of that shape is exactly what this repository
has had to retract before, so it gets measured.

WHAT IS MEASURED
----------------
For every caption and every word j, delete j from the STRING, re-encode, and ask
what happened to the words that were NOT deleted:

    retok      does a surviving word even keep its token count? Arm A can
               re-tokenise its neighbours ("a horn honking" -> "a honking"), in
               which case there is no row-to-row correspondence at all.
    1 - cos    per surviving token, old vs new conditioning vector.
    ratio      ||dE on surviving rows||_F / ||E of the deleted rows||_F.
               THIS IS THE HEADLINE: it puts the collateral motion in units of
               the thing the removal was supposed to be about. Above 1 means arm
               A moves more representation than it deletes.

Under arm B all three are 0 / undefined by construction: the surviving rows are
the tensors computed in full context, bit for bit. So this script measures the
gap between the two arms, not a property of arm A alone.

WHAT IT CANNOT SHOW
-------------------
That arm B is the RIGHT operator. It shows arm A answers a different question
(what if the prompt had been different, encoder re-reading included) than the one
a ground truth for attribution needs (what did this word contribute here).
Which question a paper wants is a choice, and this script does not make it.

    python scripts/ctxcite_armA_collateral.py --dataset test --limit 1000 \
        --out results/scores/armA_test_1000.json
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

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


def delete_span(cap: str, s: int, e: int) -> str:
    """Delete cap[s:e] and exactly one adjacent space, the way a user would."""
    if e < len(cap) and cap[e] == " ":
        return cap[:s] + cap[e + 1:]
    if s > 0 and cap[s - 1] == " ":
        return cap[:s - 1] + cap[e:]
    return cap[:s] + cap[e:]


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")

    def encode(cap, seq):
        inst = ad.prepare(cap, sequence=seq)
        E = inst.cond_tensors["description"][0][0].float()      # conditional half
        enc = tok(cap, return_offsets_mapping=True)
        return E, enc["offset_mapping"]

    def word_cols(offs, spans):
        return [[i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
                for s, e in spans]

    rows, skipped, t0 = [], 0, time.time()
    for ci in range(min(args.limit, len(captions))):
        cap = captions[ci]
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap)]
        L = len(spans)
        if L < 3:
            skipped += 1
            continue
        E0, off0 = encode(cap, sequences[ci])
        if len(off0) != E0.shape[0]:
            skipped += 1
            continue
        cols0 = word_cols(off0, spans)

        rec = {"index": ci, "L": L, "per_removal": []}
        for j in range(L):
            cap2 = delete_span(cap, *spans[j])
            spans2 = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap2)]
            if len(spans2) != L - 1:
                continue
            E1, off1 = encode(cap2, sequences[ci])
            if len(off1) != E1.shape[0]:
                continue
            cols1 = word_cols(off1, spans2)

            surv = [w for w in range(L) if w != j]          # old index of survivors
            n_retok = 0
            cos, d_num = [], 0.0
            for pos, w in enumerate(surv):
                c0, c1 = cols0[w], cols1[pos]
                if len(c0) != len(c1):
                    n_retok += 1
                    continue
                a, b = E0[c0], E1[c1]
                cos.extend((1 - torch.nn.functional.cosine_similarity(a, b, dim=-1)
                            ).tolist())
                d_num += float(((a - b) ** 2).sum())
            den = float((E0[cols0[j]] ** 2).sum())
            rec["per_removal"].append({
                "j": j, "n_surv": len(surv), "n_retok": n_retok,
                "cos": cos,
                "ratio": (d_num ** .5) / (den ** .5) if den > 0 else None,
            })
        if rec["per_removal"]:
            rows.append(rec)
        if ci < 3 or ci % 100 == 0:
            print(f"  [{ci}] L={L}  {time.time() - t0:.0f}s", flush=True)

    allcos = np.concatenate([np.asarray(p["cos"]) for r in rows
                             for p in r["per_removal"] if p["cos"]])
    ratio = np.asarray([p["ratio"] for r in rows for p in r["per_removal"]
                        if p["ratio"] is not None])
    nret = np.asarray([p["n_retok"] for r in rows for p in r["per_removal"]])
    nsur = np.asarray([p["n_surv"] for r in rows for p in r["per_removal"]])

    print(f"\n{'=' * 76}\nARM A COLLATERAL   captions={len(rows)} (skipped {skipped})  "
          f"removals={len(ratio)}")
    print(f"  surviving words re-tokenised   = {100 * nret.sum() / nsur.sum():.2f}%"
          f"  ({nret.sum()} of {nsur.sum()})")
    print(f"  removals with >=1 re-tokenised = {100 * (nret > 0).mean():.2f}%")
    print(f"  1-cos of surviving tokens      : median {np.median(allcos):.5f}  "
          f"p90 {np.percentile(allcos, 90):.5f}  max {allcos.max():.5f}")
    print(f"  ||dE surviving|| / ||E removed||: median {np.median(ratio):.4f}  "
          f"p90 {np.percentile(ratio, 90):.4f}")
    print(f"  removals where that ratio > 1  = {100 * (ratio > 1).mean():.2f}%")
    print("\n  under arm B every one of these is exactly 0 -- the surviving rows are")
    print("  the tensors computed in full context, unchanged.")

    if args.out:
        json.dump({"n_captions": len(rows),
                   "retok_rate": float(nret.sum() / nsur.sum()),
                   "cos_median": float(np.median(allcos)),
                   "ratio_median": float(np.median(ratio)),
                   "ratio_gt1": float((ratio > 1).mean()),
                   "rows": rows}, open(args.out, "w"))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
