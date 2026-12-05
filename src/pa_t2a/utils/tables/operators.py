"""The agreement axis scored against ground truths built on three removal operators.

    row deletion   key/value rows removed before the softmax (the paper's D)
    post-softmax   attention weights zeroed after the softmax (AudioGenX's lever)
    re-encoding    words deleted from the string and the prompt encoded again

The paper's ranking could favour methods whose own removal is close to the
reference's. This rebuilds the reference under the other two operators and asks
whether the ranking of the published methods survives. For each operator, D(v) is
the exhaustive drop for every removal of two and of three words, and the phi row is
that operator's own single-word drop. All three are scored on the same captions,
the ones every operator file covers (more than three words).

    python -m pa_t2a.utils.tables.operators --dataset clotho
    PA_T2A_SCORES=data/redraw python -m pa_t2a.utils.tables.operators --dataset test
"""

import argparse
import glob
import itertools
import json
import os

import numpy as np
from scipy.stats import spearmanr

from pa_t2a import names, paths
from pa_t2a.corpus import Corpus, score_paths
from pa_t2a.groundtruth.effects import RemovalEffects
from pa_t2a.predictors import Predictor
from pa_t2a.utils.tables.agreement import build

OPERATORS = (("row_deletion", "row deletion"), ("postsoftmax", "post-softmax"),
             ("reencode", "re-encoding"))
ROWS = ("phi", "atman_target_only", "loo_post_softmax", "atman_neighbours", "audiogenx",
        "chefer", "content", "ntok", "gradcam_a", "gradcam_e")
PUBLISHED = ("atman_neighbours", "audiogenx", "chefer", "gradcam_a", "gradcam_e")


def load_operator(results_dir, ds, tag):
    """index -> size -> (subsets, drops), from the chunk files of one operator."""
    files = glob.glob(os.path.join(results_dir, f"removal_{tag}_{ds}_c*of*.json"))
    if not files:
        raise FileNotFoundError(f"no removal_{tag}_{ds}_c*.json in {results_dir}; measure it "
                                f"with pa_t2a.exp.groundtruth.removal_n --operator")
    out = {}
    for f in files:
        for row in json.load(open(f)):
            subsets = list(itertools.combinations(range(row["L"]), row["size"]))
            out.setdefault(row["index"], {})[row["size"]] = (subsets, row["drops"])
    return out


def load_row_deletion(results_dir, ds):
    p = score_paths(ds, results_dir)
    fx = RemovalEffects.load(p["two"], p["three"])
    out = {}
    for i in fx.indices:
        out[i] = {}
        for size in (1, 2, 3):
            rem = fx.removals(i, size)
            out[i][size] = ([tuple(v) for v, _ in rem], [d for _, d in rem])
    return out


class OperatorPhi(Predictor):
    """phi under the operator the column is scored against."""
    unit = "word"

    def __init__(self, effects):
        super().__init__("phi")
        self.effects = effects

    def word_scores(self, corpus, index, convention):
        return np.asarray(self.effects[index][1][1], float)


def rho(predictor, corpus, effects, captions, size, convention):
    per = []
    for i in captions:
        m = predictor.word_scores(corpus, i, convention)
        if m is None:
            continue
        subsets, d = effects[i][size]
        s = np.array([sum(m[j] for j in v) for v in subsets])
        if len(d) < 3 or np.std(s) == 0:
            continue
        r = spearmanr(s, d).statistic
        if np.isfinite(r):
            per.append(r)
    return float(np.median(per))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=("test", "clotho"))
    ap.add_argument("--masks", default=None, help="packed AudioGenX masks; default: the "
                    "ones that belong to the score set in use")
    ap.add_argument("--pos", action="store_true", help="add `content` (needs spaCy)")
    args = ap.parse_args()
    ds, r = args.dataset, paths.SCORES
    corpus = Corpus.load(ds, r)
    effects = {"row_deletion": load_row_deletion(r, ds)}
    for tag, _ in OPERATORS[1:]:
        effects[tag] = load_operator(r, ds, tag)
    preds = build(corpus, r, args.masks or paths.packed_masks(ds), args.pos)

    where = os.path.relpath(r, paths.ROOT)
    print(f"{ds} ({where}): agreement axis, median over captions of Spearman's rho, "
          f"against the removal effects of three operators")
    for size in (2, 3):
        captions = [i for i in corpus.indices
                    if all(i in effects[t] and {1, size} <= set(effects[t][i])
                           for t, _ in OPERATORS)]
        print(f"\n  removals of {size} words, {len(captions)} captions covered by every operator")
        head = "".join(f"{label:>14}" for _, label in OPERATORS)
        print(f"  {'':<38}{'SUM':^42}{'MEAN':^42}")
        print(f"  {'':<38}{head}{head}")
        table = {}
        for name in ROWS:
            if name != "phi" and name not in preds:
                continue
            cells = []
            for conv in ("sum", "mean"):
                for tag, _ in OPERATORS:
                    p = OperatorPhi(effects[tag]) if name == "phi" else preds[name]
                    cells.append(rho(p, corpus, effects[tag], captions, size, conv))
            table[name] = cells
            label = "phi, same operator" if name == "phi" else names.label(name)
            print(f"  {label:<38}" + "".join(f"{c:>14.3f}" for c in cells))
        print()
        for j, (conv, (tag, label)) in enumerate(itertools.product(("sum", "mean"), OPERATORS)):
            order = sorted((m for m in PUBLISHED if m in table), key=lambda m: -table[m][j])
            print(f"    published methods, {conv:<4} {label:<13} "
                  + " > ".join(names.label(m) for m in order))
    if "audiogenx" not in preds:
        print(f"\n  AudioGenX row skipped: no masks at "
              f"{os.path.relpath(args.masks or paths.packed_masks(ds), paths.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
