"""Per-word removal effects under a chosen removal operator.

One script for what used to be three, because the operators differ only in the
three properties the paper prices:

    --operator row_deletion      x0, before the softmax          the ground truth, phi
    --operator post_softmax      x0, after the softmax           the LOO reference point
    --operator atman             x0.1, before, target only       AtMan with its scope off
    --operator atman --neighbours  x0.1, before, + similar words AtMan as published

Cost is one forward per word plus one for the baseline.

    python scripts/measure_effects.py --dataset test --limit 1000 \
        --operator post_softmax --out results/scores/eq2occl_test_1000.json
"""

import argparse
import json
import os
import re
import sys
import time

import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from pa_tta.methods import atman                                   # noqa: E402
from pa_tta.model.likelihood import Likelihood                     # noqa: E402
from pa_tta.model.operator import (PostSoftmaxMask, PreSoftmaxScaling,   # noqa: E402
                                   RowDeletion, TARGET_ONLY, WITH_NEIGHBOURS)


def build_operator(name: str, neighbours: bool):
    if name == "row_deletion":
        return RowDeletion()
    if name == "post_softmax":
        return PostSoftmaxMask()
    if name == "atman":
        return PreSoftmaxScaling(
            scope=WITH_NEIGHBOURS if neighbours else TARGET_ONLY)
    raise ValueError(f"unknown operator {name!r}")


def word_columns(caption: str, tokenizer):
    """T5 token columns per whitespace word, via the offset mapping."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", caption)]
    offsets = tokenizer(caption, return_offsets_mapping=True)["offset_mapping"]
    cols = []
    for start, end in spans:
        cols.append([t for t, (a, b) in enumerate(offsets)
                     if a < end and b > start and b > a])
    return cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--operator", default="post_softmax",
                    choices=("row_deletion", "post_softmax", "atman"))
    ap.add_argument("--neighbours", action="store_true",
                    help="AtMan only: also suppress words similar to the target")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from pa_tta.adapters.audiogen import AudioGenAdapter
    from transformers import AutoTokenizer

    data = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data, "sequences.pt"), map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base")

    adapter = AudioGenAdapter()
    adapter.lm.eval()
    adapter.lm.float()
    if args.operator == "atman":
        atman.install_atman_hook()
    f = Likelihood(adapter)
    operator = build_operator(args.operator, args.neighbours)
    print(f"{operator}\n")

    rows, t0 = [], time.time()
    for ci in range(min(args.limit, len(captions))):
        caption = captions[ci]
        instance = adapter.prepare(caption, sequence=sequences[ci])
        cols = word_columns(caption, tokenizer)
        if max((max(c) for c in cols if c), default=-1) >= int(instance.n_text):
            continue
        baseline = f(instance)
        scores = [f.removal_effect(instance, operator, c, baseline) if c else 0.0
                  for c in cols]
        rows.append({"index": ci, "caption": caption, "L": len(cols),
                     "f_full": baseline, "effect": scores})
        if ci < 3 or ci % 50 == 0:
            print(f"  [{ci}] L={len(cols)} {time.time() - t0:.0f}s", flush=True)
        if args.out and len(rows) % 20 == 0:
            json.dump(rows, open(args.out, "w"))

    if args.out:
        json.dump(rows, open(args.out, "w"))
        print(f"\nwrote {args.out} n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
