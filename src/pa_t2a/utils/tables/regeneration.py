"""Print the regeneration-axis tables (Panel A and Panel B) from stored scores.

CPU only, no model and no PaSST: the per-caption scores are already committed.

    python -m pa_t2a.utils.tables.regeneration --dataset test
    python -m pa_t2a.utils.tables.regeneration --dataset clotho
"""

import argparse
import os
import sys


from pa_t2a import names                                    # noqa: E402
from pa_t2a.axes.regeneration import RegenerationAxis       # noqa: E402

from pa_t2a import paths

SUFFIX = {"test": "_test", "clotho": "_clotho"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=sorted(SUFFIX))
    args = ap.parse_args()

    r = paths.SCORES
    s = SUFFIX[args.dataset]
    axis = RegenerationAxis.from_results(f"{r}/regen_methods{s}_passt.json",
                                         f"{r}/regen_methods{s}_embed.json")

    print(f"REGENERATION AXIS — {args.dataset}\n")
    print("Panel A — per method")
    print(f"  {'method':<38}" + "".join(f"{names.label(m):>34}" for m in names.METRICS))
    for m in axis.methods:
        cells = "".join(f"{str(axis.per_method(k, m)):>34}" for k in names.METRICS)
        print(f"  {names.label(m):<38}{cells}")
    print(f"\n  seed floor: ED {axis.seed_floor('ed')}   KL {axis.seed_floor('kl')}")

    print("\nPanel B — paired, only where the two methods picked differently")
    pairs = [("chefer", "audiogenx"), ("chefer", "atman_neighbours"),
             ("chefer", "gradcam_a"), ("chefer", "gradcam_e"),
             ("phi", "chefer"), ("phi", "atman_neighbours"), ("phi", "audiogenx"),
             ("phi", "gradcam_a"), ("phi", "gradcam_e")]
    print(f"  {'contrast':<38}" + "".join(f"{names.label(k):>34}" for k in names.METRICS))
    for a, b in pairs:
        if a not in axis.methods or b not in axis.methods:
            continue
        cells = "".join(f"{str(axis.contrast(k, a, b)):>34}" for k in names.METRICS)
        print(f"  {names.label(a) + ' - ' + names.label(b):<38}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
