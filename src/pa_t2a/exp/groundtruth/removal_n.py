"""Every removal of a given size, enumerated exhaustively.

    D(v) > D(all)

means the remaining words are not giving the model less information but worse
information, so f(v) has stopped answering what those words contributed. Both
sides use the same operator -- row deletion unless `--operator` says otherwise --
and no caption is filtered out, because a length filter drops exactly the
captions the rate is highest on and would report a smaller number for a reason
that has nothing to do with removal.

(An earlier draft justified that by saying contamination tracks |v|/L, the
fraction of the prompt removed. It does not: within a fixed ratio, short
captions are still worse. The ratio was a detour taken before size four could
be enumerated directly, and enumerating it is what replaced the argument.)

The drops are stored in `itertools.combinations(range(L), size)` order, so the
subsets themselves need no space. Storing them is what lets the agreement axis
be scored at this size, not only checked for contamination.

    # one chunk of sixteen; run 0..15 and the table merges them
    python -m pa_t2a.exp.groundtruth.removal_n --dataset test --size 4 --chunk 0 --nchunk 16 \
        --out data/paper/scores/removal_four_test_c0of16.json

`--operator` measures the same removals under another removal operator, which
`pa_t2a.utils.tables.operators` scores the agreement axis against:

    python -m pa_t2a.exp.groundtruth.removal_n --dataset clotho --sizes 1,2,3 \
        --operator reencode --chunk 0 --nchunk 16 \
        --out data/paper/scores/removal_reencode_clotho_c0of16.json
"""

import argparse
import itertools
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch


from pa_t2a.model.likelihood import Likelihood                     # noqa: E402
from pa_t2a.model.operator import PostSoftmaxMask, RowDeletion     # noqa: E402

from pa_t2a import paths


def word_columns(caption, tokenizer):
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", caption)]
    offsets = tokenizer(caption, return_offsets_mapping=True)["offset_mapping"]
    return [[t for t, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
            for start, end in spans]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--size", type=int, default=4)
    ap.add_argument("--sizes", default=None,
                    help="comma-separated sizes; overrides --size")
    ap.add_argument("--samples", type=int, default=0,
                    help="draws per caption per size; 0 enumerates every subset")
    ap.add_argument("--min-words", type=int, default=0,
                    help="fixed caption set, so a curve over sizes compares like "
                         "with like instead of drifting toward longer captions")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunk", type=int, default=1)
    ap.add_argument("--indices", default=None,
                    help="caption indices to run: a file with one per line, "
                         "or a comma-separated list. For finishing a partial run.")
    ap.add_argument("--operator", default="row_deletion",
                    choices=("row_deletion", "post_softmax", "reencode"),
                    help="row_deletion is the paper's D; post_softmax is AudioGenX's "
                         "lever; reencode deletes the words from the string and "
                         "encodes the prompt again")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from pa_t2a.adapters.audiogen import AudioGenAdapter
    from transformers import AutoTokenizer

    data = os.path.join(paths.AUDIOGENX, "data", args.dataset)
    captions = pd.read_csv(os.path.join(data, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data, "sequences.pt"), map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base")

    adapter = AudioGenAdapter()
    adapter.lm.eval()
    adapter.lm.float()
    f = Likelihood(adapter)
    operator = {"row_deletion": RowDeletion(), "post_softmax": PostSoftmaxMask(),
                "reencode": None}[args.operator]

    wanted = None
    if args.indices:
        text = (open(args.indices).read() if os.path.exists(args.indices)
                else args.indices)
        wanted = {int(x) for x in text.replace(",", " ").split()}
        print(f"restricted to {len(wanted)} captions")
    # C(L,4) spans two orders of magnitude across captions, so striding by index
    # leaves some chunks four times the work of others. Assign by cost instead.
    from math import comb
    sizes = ([int(x) for x in args.sizes.split(",")] if args.sizes else [args.size])
    def cost_of(n):
        return sum(min(comb(n, k), args.samples or comb(n, k))
                   for k in sizes if n > k)
    costs = []
    for ci in range(min(args.limit, len(captions))):
        n = len(re.findall(r"\S+", captions[ci]))
        if n > max(sizes) and n >= args.min_words:
            costs.append((cost_of(n), ci))
    loads = [0] * args.nchunk
    mine = set()
    for cost, ci in sorted(costs, reverse=True):
        b = min(range(args.nchunk), key=lambda k: loads[k])
        loads[b] += cost
        if b == args.chunk:
            mine.add(ci)

    rows, t0 = [], time.time()
    for ci in range(min(args.limit, len(captions))):
        if wanted is not None:
            if ci not in wanted:
                continue
        elif ci not in mine:
            continue
        caption = captions[ci]
        instance = adapter.prepare(caption, sequence=sequences[ci])
        cols = word_columns(caption, tokenizer)
        L = len(cols)
        if L <= max(sizes) or L < args.min_words or \
                max((max(c) for c in cols if c), default=-1) >= int(instance.n_text):
            continue
        baseline = f(instance)
        words = re.findall(r"\S+", caption)

        def effect(v):
            if operator is None:
                kept = " ".join(w for j, w in enumerate(words) if j not in set(v))
                return baseline - f(instance, conditions=adapter.conditions(kept))
            return f.removal_effect(instance, operator,
                                    [t for w in v for t in cols[w]], baseline)

        d_all = effect(range(L))
        for size in sizes:
            total = comb(L, size)
            if args.samples and total > args.samples:
                rng = np.random.default_rng(1000 * ci + size)
                seen, subsets = set(), []
                while len(subsets) < args.samples:
                    v = tuple(sorted(rng.choice(L, size, replace=False).tolist()))
                    if v not in seen:
                        seen.add(v)
                        subsets.append(v)
                exhaustive = False
            else:
                subsets = list(itertools.combinations(range(L), size))
                exhaustive = True
            d = np.asarray([effect(v) for v in subsets])
            rows.append({"index": ci, "L": L, "size": size, "operator": args.operator,
                         "f_full": baseline,
                         "d_all": d_all, "n_subsets": len(d), "exhaustive": exhaustive,
                         "n_contaminated": int((d > d_all).sum()),
                         "subsets": [list(v) for v in subsets] if not exhaustive else None,
                         "drops": [float(x) for x in d]})
        if len(rows) % 10 == 0:
            done = sum(r["n_subsets"] for r in rows)
            print(f"  {len(rows)} captions, {done} subsets, {time.time() - t0:.0f}s",
                  flush=True)
        if args.out and len(rows) % 10 == 0:
            json.dump(rows, open(args.out, "w"))
    if args.out:
        json.dump(rows, open(args.out, "w"))
        print(f"\nwrote {args.out}  captions={len(rows)}  "
              f"subsets={sum(r['n_subsets'] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
