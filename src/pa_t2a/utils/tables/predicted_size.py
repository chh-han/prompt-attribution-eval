"""Table 3 at the size AudioGenX predicts.

The agreement axis exactly as in Table 3 -- rho = median over captions of
Spearman(sum of a predictor's word scores over v, D(v)), D(v) by row deletion on
the fixed sequence -- with one thing changed: the removals v have, for each
caption, the size AudioGenX's own mask predicts, n = round(mean(mask) * L) words,
instead of 2, 3 or 4 for every caption.

CPU only: the removals are in `removal_agxsize_<ds>_c*of*.json`, written by
`pa_t2a.exp.groundtruth.removal_agx_size`. C(L, n) is too large to enumerate at
these sizes, so each caption has up to 256 distinct removals, all of them when
there are fewer.

    python -m pa_t2a.utils.tables.predicted_size --dataset clotho
    PA_T2A_SET=redraw python -m pa_t2a.utils.tables.predicted_size --dataset test
"""

import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

from pa_t2a import names, paths, predictors
from pa_t2a.axes.agreement import AgreementAxis, N_BOOT, N_DRAWS
from pa_t2a.corpus import Corpus
from pa_t2a.utils.tables.agreement import build


class AtPredictedSize:
    """The measured removals, one size per caption."""

    def __init__(self, rows):
        self.rows = {r["index"]: r for r in rows}

    def removals(self, i, size):
        r = self.rows[i]                      # KeyError when the caption was not measured
        return list(zip([tuple(v) for v in r["subsets"]], r["drops"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="clotho", choices=("test", "clotho"))
    ap.add_argument("--dir", default=None,
                    help="where the removals are, if not in the score set")
    ap.add_argument("--no-pos", action="store_true")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    args = ap.parse_args()

    pattern = os.path.join(args.dir or paths.SCORES,
                           f"removal_agxsize_{args.dataset}_c*of*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no {os.path.relpath(pattern, paths.ROOT)}; measure it with "
                         f"pa_t2a.exp.groundtruth.removal_agx_size")
    by_index = {}
    for f in files:
        for r in json.load(open(f)):
            by_index.setdefault(r["index"], r)
    rows = [by_index[i] for i in sorted(by_index)]
    corpus = Corpus.load(args.dataset, paths.SCORES)
    corpus.indices = [i for i in corpus.indices if i in by_index]
    axis = AgreementAxis(corpus, AtPredictedSize(rows))
    SIZE = 99                                 # any value above 2: the size is per caption
    preds = build(corpus, paths.SCORES, paths.packed_masks(args.dataset), not args.no_pos)

    used = [by_index[i] for i in corpus.indices]
    size = np.array([r["size"] for r in used])
    L = np.array([r["L"] for r in used])
    share = np.array([r["share"] for r in used])
    print(f"{args.dataset} ({os.path.relpath(paths.SCORES, paths.ROOT)}): {len(used)} captions, "
          f"scored against removals of the size AudioGenX predicts "
          f"({sum(r['n_subsets'] for r in used):,} removals, "
          f"{sum(r['exhaustive'] for r in used)} captions enumerated in full)")
    print(f"  mask size as a share of the prompt: median {np.median(share):.3f}"
          f" | words removed n: median {np.median(size):.0f}, mean {size.mean():.2f}, "
          f"range {size.min()}..{size.max()} | n/L median {np.median(size / L):.3f}")
    hist = {int(k): int((size == k).sum()) for k in np.unique(size)}
    print(f"  captions per n: {hist}")
    cont = np.array([r["n_contaminated"] / r["n_subsets"] for r in used])
    print(f"  contamination D(v) > D(all): macro {100 * cont.mean():.2f}%, micro "
          f"{100 * sum(r['n_contaminated'] for r in used) / sum(r['n_subsets'] for r in used):.2f}%")

    draws = {c: axis.random_anchor(c, args.draws, SIZE) for c in ("sum", "mean")}
    anchor = {c: float(v.mean()) for c, v in draws.items()}
    rho = {n: {c: axis.rho(p, c, args.boot, SIZE) for c in ("sum", "mean")}
           for n, p in preds.items()}
    phi = {c: rho["phi"][c].median for c in ("sum", "mean")}
    print(f"\n  attainment A = (rho - rho_random) / (rho_phi - rho_random), "
          f"rho_random = mean of {args.draws} draws")
    print(f"  {'predictor':<38}{'SUM rho':>9}{'A':>8}{'  95% CI':>20}"
          f"{'MEAN rho':>10}{'A':>8}{'  95% CI':>20}{'n':>6}{'  unit':>7}")
    for name in names.AGREEMENT_ORDER:
        if name not in rho:
            continue
        cells = ""
        for c in ("sum", "mean"):
            e = rho[name][c]
            a = 100 * axis.attainment(e.median, phi[c], anchor[c])
            cells += f"{e.median:>+10.4f}{a:>7.1f}%  [{e.lo:+.3f},{e.hi:+.3f}]"
        print(f"  {names.label(name):<38}{cells}{rho[name]['sum'].n:>6}{preds[name].unit:>7}")
    print(f"  {names.label('random'):<38}{anchor['sum']:>+10.4f}{0.0:>7.1f}%"
          f"{'':>18}{anchor['mean']:>+10.4f}{0.0:>7.1f}%")

    # AtMan against AudioGenX on the same captions: difference of the two medians,
    # captions resampled together
    def per_caption(p, conv):
        out = {}
        for i in corpus.indices:
            m = p.word_scores(corpus, i, conv)
            if m is None:
                continue
            combos, d = axis._targets(i, SIZE)
            s = np.array([sum(m[j] for j in v) for v in combos])
            if len(d) < 3 or not np.isfinite(s).all() or np.std(s) == 0:
                continue
            r = spearmanr(s, np.array(d)).statistic
            if np.isfinite(r):
                out[i] = r
        return out

    print("\n  AtMan - AudioGenX, difference of median rho on the captions both score, "
          f"95% bootstrap interval ({args.boot} resamples)")
    rng = np.random.default_rng(0)
    for conv in ("sum", "mean"):
        a, g = per_caption(preds["atman_neighbours"], conv), per_caption(preds["audiogenx"], conv)
        common = sorted(set(a) & set(g))
        A, G = np.array([a[i] for i in common]), np.array([g[i] for i in common])
        diff = np.median(A) - np.median(G)
        idx = rng.integers(0, len(common), (args.boot, len(common)))
        boot = np.median(A[idx], axis=1) - np.median(G[idx], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lead = "AtMan" if lo > 0 else ("AudioGenX" if hi < 0 else "neither")
        print(f"    {conv:<5} {diff:+.4f}  [{lo:+.4f}, {hi:+.4f}]  ahead: {lead}   "
              f"(n={len(common)}; AtMan higher on {100 * (A > G).mean():.1f}% of captions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
