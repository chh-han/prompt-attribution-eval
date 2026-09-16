"""Print contamination by removal size and by removed fraction.

CPU only. Sizes one to three come from the exhaustive pair and triple files;
size four, if it has been enumerated, is merged in from its own run.

    python scripts/table_contamination.py --dataset test
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from pa_tta.corpus import CORPORA                                  # noqa: E402
from pa_tta.groundtruth.contamination import Contamination         # noqa: E402
from pa_tta.groundtruth.effects import RemovalEffects              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=sorted(CORPORA))
    ap.add_argument("--long", type=int, default=10)
    args = ap.parse_args()

    r = os.path.join(REPO, "results", "scores")
    fx = RemovalEffects.load(f"{r}/{CORPORA[args.dataset][0]}",
                             f"{r}/ctxtriples_{args.dataset}_c*.json")
    c = Contamination.from_effects(fx)
    for pattern in (f"{r}/removals_{args.dataset}_k*_c*.json",
                    f"{r}/size5_{args.dataset}_c*.json",
                    f"{r}/curve_{args.dataset}_c*.json"):
        extra = Contamination.from_files(pattern)
        if extra.sizes and "curve" not in pattern:
            c = c.merged_with(extra)

    print(f"{args.dataset}: contamination, D(v) > D(all), row deletion on both sides\n")
    print(f"  {'|v|':>4}{'median |v|/L':>14}{'micro':>9}{'macro':>9}"
          f"{f'macro L>={args.long}':>14}{'captions':>10}{'subsets':>11}")
    for size in c.sizes:
        print(f"  {size:>4}{c.median_ratio(size):>14.2f}{c.micro(size):>8.2f}%"
              f"{c.macro(size):>8.2f}%{c.macro(size, min_words=args.long):>13.2f}%"
              f"{c.n_captions(size):>10}{c.n_subsets(size):>11}")
    if 4 not in c.sizes:
        print("  (size 4 not enumerated for this corpus)")

    print(f"\n  by removed fraction, all sizes pooled")
    print(f"  {'|v|/L':>10}{'share':>9}{'subsets':>11}")
    for (lo, hi), (share, n) in c.by_ratio().items():
        print(f"  {f'{lo:.1f}-{hi:.1f}':>10}{share:>8.2f}%{n:>11}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
