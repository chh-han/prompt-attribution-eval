"""Print the range and truncation tables from the exhaustive removal effects.

CPU only. Covers what the paper claims about where the ground truth stops:
contamination under both weightings, contamination against |v|/L, the order-1/2/3
reconstruction of the enumerated triples, and the Mobius identity check that
makes the order-2 residual exact rather than approximate.

    python scripts/table_expansion.py --dataset test
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from pa_tta.groundtruth.effects import RemovalEffects        # noqa: E402

PAIRS = {"test": "ctxpairs_test_1000_fp32.json", "clotho": "ctxpairs_clotho_1045_fp32.json"}
EXAMPLE = {"test": (0, (5, 6, 7))}     # "... a horn honking loudly"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=sorted(PAIRS))
    args = ap.parse_args()

    r = os.path.join(REPO, "results", "scores")
    fx = RemovalEffects.load(f"{r}/{PAIRS[args.dataset]}",
                             f"{r}/ctxtriples_{args.dataset}_c*.json")
    n_triples = sum(len(fx.triples(i)) for i in fx.indices)
    print(f"{args.dataset}: {len(fx.indices)} captions, {n_triples} enumerated triples\n")

    # contamination lives in table_contamination.py: it is a question about the
    # operator, not about the expansion, and the two can disagree.
    print("\nTruncation — reconstructing the enumerated triples")
    mag = fx.magnitudes()
    print(f"  median |phi| {mag['phi']:.5f}   |I2| {mag['I2']:.5f}   |I3| {mag['I3']:.5f}")
    print(f"  |I2|/|phi| {mag['I2/phi']:.3f}   |I3|/|phi| {mag['I3/phi']:.3f}")
    overall, per = fx.r2_overall(), fx.r2_per_caption()
    print(f"  {'':<16}{'order 1':>10}{'order 2':>10}{'order 3':>10}")
    print(f"  {'R2 overall':<16}{overall[1]:>10.4f}{overall[2]:>10.4f}{overall[3]:>10.4f}")
    print(f"  {'R2 per caption':<16}{per[1]:>10.4f}{per[2]:>10.4f}{per[3]:>10.4f}"
          f"   (n={per['n']} captions with >=4 triples)")
    print(f"  order 3 is exact by construction: max |D(jkl) - expansion| = "
          f"{fx.mobius_residual():.3e}")

    print(f"\nAdditivity at order 2 — per-caption R2 of phi(j)+phi(k) vs D(j,k)")
    print(f"  {fx.additive_r2()}")

    if args.dataset in EXAMPLE:
        i, words = EXAMPLE[args.dataset]
        e = fx.worked_example(i, words)
        print(f"\nWorked example — caption {i}, removing words {words}")
        print(f"  measured D   {e['measured']:.4f}")
        print(f"  order 1      {e['order1']:.4f}   error {e['order1_error']:.4f}")
        print(f"  order 2      {e['order2']:.4f}   error {e['order2_error']:.4f}")
        print(f"  I3           {e['I3']:.4f}   <- equals the order-2 error")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
