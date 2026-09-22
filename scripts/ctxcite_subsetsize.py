"""Does f(v) still mean the same thing when v gets big? Drop vs subset size.

WHY THIS COMES BEFORE ANY EXHAUSTIVE RUN
----------------------------------------
Enumerating all 2^L subsets sounds like it gives the "true" Shapley/interaction
values, but the subset sizes are BINOMIAL: at L=12, 81% of the 4096 subsets
remove between 4 and 8 words, and |v|=6 alone is 924 of them. So if f(v) stops
measuring "what those words contributed" somewhere around the middle sizes, then
most of an exhaustive run is contaminated -- and so is any Shapley value averaged
over it, and so is any LDS check that validates a proxy against it.

Removing 8 of 10 words leaves "dog thunder". Arm B does not re-encode the string,
so the surviving vectors are still the ones computed in full context -- that
mitigates the problem but does not remove it: cross-attention with two keys left
is outside anything the decoder saw in training.

WHAT IS MEASURED
----------------
20 captions x |v| in {1,2,4,8} x up to 8 random subsets each, arm B, plus two
anchors per caption: f(full) and f(empty text).

    D(k)      mean drop at size k
    D(k)/k    drop PER REMOVED WORD -- flat means the pieces roughly add and the
              size does not change what f measures; growing means something else
              starts contributing at larger k, and where it bends is the usable
              ceiling.
    spread    SD of the drop within a caption at fixed k. If SD at k=8 is far
              more than 8x the SD at k=1, then at that size f is reading "was
              this an unlucky subset" rather than "how many words went".

    python scripts/ctxcite_subsetsize.py --dataset test --limit 20 \
        --sizes 1,2,4,8 --samples 8 \
        --out results/scores/ctxsize_test_20_1,2,4,8.json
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
    ap.add_argument("--limit", type=int, default=20, help="captions")
    ap.add_argument("--sizes", default="1,2,4,8")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--min-words", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")
    rng = np.random.default_rng(args.seed)

    def score(inst, cond):
        seq2 = torch.cat([inst.seq, inst.seq], dim=0)
        with ad.explainer.autocast:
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

    rows, used, ci, t0 = [], 0, 0, time.time()
    while used < args.limit and ci < len(captions):
        cap = captions[ci]
        ci += 1
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap)]
        if len(spans) < args.min_words:
            continue
        inst = ad.prepare(cap, sequence=sequences[ci - 1])
        enc = tok(cap, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        if len(offs) != inst.cond_tensors["description"][0].shape[1]:
            continue
        cols = [[i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
                for s, e in spans]
        L = len(spans)

        f0 = score(inst, inst.cond_tensors)
        empty = ad.prepare("", sequence=sequences[ci - 1])
        f_empty = score(empty, empty.cond_tensors)

        rec = {"index": ci - 1, "caption": cap, "L": L, "J": len(offs),
               "f_full": f0, "d_empty": f0 - f_empty, "by_k": {}}
        for k in sizes:
            if k >= L:
                continue
            seen, ds, ntok = set(), [], []
            for _ in range(args.samples * 4):
                if len(ds) >= args.samples:
                    break
                v = tuple(sorted(rng.choice(L, k, replace=False).tolist()))
                if v in seen:
                    continue
                seen.add(v)
                idx = [i for w in v for i in cols[w]]
                ds.append(f0 - score(inst, drop_rows(inst.cond_tensors, idx)))
                ntok.append(len(idx))
            rec["by_k"][k] = {"drops": ds, "n_tok_removed": ntok}
        rows.append(rec)
        used += 1
        print(f"  [{ci - 1}] L={L}  f_full={f0:.4f}  d_empty={f0 - f_empty:+.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)

    print(f"\n{'=' * 78}\nSUBSET SIZE SCALING  captions={len(rows)}  "
          f"samples/size={args.samples}")
    print(f"  {'|v|':>4}{'n':>6}{'D(k)':>10}{'D(k)/k':>10}{'ratio to k=1':>14}"
          f"{'SD within':>11}{'SD/SD(1)':>10}{'D(k)/D(all)':>13}")
    base_dk, base_sd = None, None
    summary = {}
    for k in sizes:
        allv, sds, rel = [], [], []
        for r in rows:
            if k not in r["by_k"]:
                continue
            d = np.asarray(r["by_k"][k]["drops"], float)
            allv.extend(d.tolist())
            if len(d) > 1:
                sds.append(d.std(ddof=1))
            if r["d_empty"] > 0:
                rel.extend((d / r["d_empty"]).tolist())
        if not allv:
            continue
        a = np.asarray(allv)
        dk, sd = a.mean(), float(np.mean(sds)) if sds else float("nan")
        if base_dk is None:
            base_dk, base_sd = dk, sd
        summary[k] = {"D": dk, "D_per_word": dk / k, "sd": sd,
                      "rel_to_full": float(np.mean(rel)) if rel else float("nan")}
        print(f"  {k:>4}{len(a):>6}{dk:>10.5f}{dk / k:>10.5f}"
              f"{(dk / k) / (base_dk / 1):>14.3f}{sd:>11.5f}{sd / base_sd:>10.2f}"
              f"{summary[k]['rel_to_full']:>13.3f}")
    print("\n  D(k)/k flat  -> the pieces roughly add; size does not change what f measures")
    print("  D(k)/k grows -> something else enters at larger k; the bend is the ceiling")
    print("  SD/SD(1) >> k -> at this size f reads 'unlucky subset', not 'how many words'")
    print(f"  D(k)/D(all): 1.0 means removing k words already hurts as much as removing"
          f" the whole caption")

    if args.out:
        json.dump({"summary": {str(k): v for k, v in summary.items()}, "rows": rows},
                  open(args.out, "w"))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
