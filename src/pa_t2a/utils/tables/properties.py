"""Table 4: what each of the three properties of a removal is worth.

phi, AtMan and their two reference variants differ in three properties, and each
pair below changes exactly one of them:

    (i)   position   the removal applies before or after the cross-attention
                     softmax                phi -> phi, post-softmax mask
    (ii)  operation  the scored word's embedding is removed from the key and
                     value rows, or the attention paid to it is suppressed by a
                     fixed factor           phi -> AtMan, target word only
    (iii) scope      the operation reaches the scored word alone, or the scored
                     word together with the words most similar to it
                                            AtMan -> AtMan, target word only

Each cell is the second predictor's rho_n minus the first's, so a negative value
means the variant correlates less with the removal effects. These are differences
of rows already in Table 3; the rho values are recomputed here rather than parsed
back out of that table's printed output.

Only the medians are needed, so the bootstrap is off by default.

    python -m pa_t2a.utils.tables.properties --size 4
"""

import argparse

from pa_t2a import paths
from pa_t2a.axes.agreement import AgreementAxis
from pa_t2a.corpus import CORPORA, Corpus, score_paths
from pa_t2a.groundtruth.effects import RemovalEffects
from pa_t2a import predictors

#: (label, first, second) -- second minus first
PAIRS = (
    ("(i) Position (before/after softmax)", "phi", "loo_post_softmax"),
    ("(ii) Operation (remove/suppress text embedding)", "phi", "atman_target_only"),
    ("(iii) Scope (suppress similar text embedding together or not)",
     "atman_neighbours", "atman_target_only"),
)


def build(dataset: str):
    n = CORPORA[dataset][1]
    s = paths.SCORES
    return {
        "phi": predictors.GroundTruth("phi"),
        "loo_post_softmax": predictors.StoredWordScores(
            "loo_post_softmax", f"{s}/postsoftmax_{dataset}_{n}.json", "eq2_occl_word"),
        "atman_target_only": predictors.StoredTokenScores(
            "atman_target_only", f"{s}/atman_{dataset}_{n}.json", "atman_nc"),
        "atman_neighbours": predictors.StoredTokenScores(
            "atman_neighbours", f"{s}/atman_{dataset}_{n}.json", "atman"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(sorted(CORPORA)))
    ap.add_argument("--size", type=int, default=4,
                    help="removal size the differences are taken at")
    ap.add_argument("--boot", type=int, default=0)
    args = ap.parse_args()
    names = args.datasets.split(",")

    rho = {}
    for ds in names:
        corpus = Corpus.load(ds)
        effects = None
        if args.size > 2:
            p = score_paths(ds)
            effects = RemovalEffects.load(p["pairs"], p["triples"], p["removals"])
        axis = AgreementAxis(corpus, effects)
        preds = build(ds)
        for key, pred in preds.items():
            for conv in ("sum", "mean"):
                rho[(ds, key, conv)] = axis.rho(pred, conv, args.boot, args.size).median

    print(f"Change in rho_n at removals of {args.size} words. A negative value "
          f"means the\nvariant correlates less with the removal effects.\n")
    # the paper names the AudioCaps split "AC"; the corpus key is "test"
    SHORT = {"test": "AC", "clotho": "Cl"}
    cols = [(ds, conv) for ds in names for conv in ("sum", "mean")]
    head = "".join(f"{SHORT.get(ds, ds) + ' ' + conv.title():>11}"
                   for ds, conv in cols)
    print(f"  {'':<62}{head}")
    for label, first, second in PAIRS:
        cells = "".join(
            f"{rho[(ds, second, conv)] - rho[(ds, first, conv)]:>+11.2f}"
            for ds, conv in cols)
        print(f"  {label:<62}{cells}")
    print("\n  Rows are the difference between two predictors of Table 3, one "
          "property apart.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
