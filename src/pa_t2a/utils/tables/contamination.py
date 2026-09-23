"""Print the contamination rate at each removal size.

    D(v) > D(all)

means removing PART of a caption hurt the likelihood more than removing all of
it, so f(v) has stopped reporting what those words contributed. The rate is how
often that happens, and it is what bounds the range the expansion is kept to.

CPU only. Sizes one to three come from the exhaustive pair and triple files;
size four, if it has been enumerated, is merged in from its own run.

Report the macro rate. The micro rate is dominated by long captions and is not
even monotone in size, so it is printed beside it only to show that.

This table used to carry the removed fraction |v|/L -- a column of median
ratios, and a second block pooling every size into ratio bins. Both are gone.
They belonged to the argument that contamination really tracks |v|/L rather
than size, which is retracted: within a fixed ratio, short captions are still
worse. It was a detour taken before size four could be enumerated directly, and
measuring each size is what replaced it. Printing the ratios next to the rates
was an invitation to read the retracted relationship straight off the table.

    python -m pa_t2a.utils.tables.contamination --dataset test
"""

import argparse
import os
import sys


from pa_t2a.corpus import CORPORA, score_paths                     # noqa: E402
from pa_t2a.groundtruth.contamination import Contamination         # noqa: E402
from pa_t2a.groundtruth.effects import RemovalEffects              # noqa: E402

from pa_t2a import paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=sorted(CORPORA))
    ap.add_argument("--long", type=int, default=10)
    args = ap.parse_args()

    p = score_paths(args.dataset, paths.SCORES)
    c = Contamination.from_effects(RemovalEffects.load(p["two"], p["three"]))
    # Only the per-size enumerations are merged. The same criterion was also
    # measured on a caption set held FIXED across sizes -- the range curve, which
    # reaches size 8 -- and that is deliberately kept out: pooling it in would
    # count those captions twice. It is a separate measurement, not redistributed
    # here, and no table in this repository reads it.
    for key in ("four", "five"):
        extra = Contamination.from_files(p[key])
        if extra.sizes:
            c = c.merged_with(extra)

    print(f"{args.dataset}: contamination, D(v) > D(all), row deletion on both sides\n")
    print(f"  {'|v|':>4}{'macro':>9}{'micro':>9}"
          f"{f'macro L>={args.long}':>14}{'captions':>10}{'subsets':>11}")
    for size in c.sizes:
        print(f"  {size:>4}{c.macro(size):>8.2f}%{c.micro(size):>8.2f}%"
              f"{c.macro(size, min_words=args.long):>13.2f}%"
              f"{c.n_captions(size):>10}{c.n_subsets(size):>11}")
    if 4 not in c.sizes:
        print("  (size 4 not enumerated for this corpus)")
    print("\n  The rate rises smoothly with size: there is no cliff, so where to "
          "cut the\n  expansion is a tolerance and this is its price.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
