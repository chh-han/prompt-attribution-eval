"""Print the agreement-axis table under both aggregation conventions.

CPU only. `--pos` adds the `content` row and needs spaCy. `--size 3|4` scores
against removals of exactly that many words instead of pairs.

    python scripts/table_agreement.py --dataset test --pos
    python scripts/table_agreement.py --dataset clotho --pos --size 4

`--picks FILE` narrows the corpus to the single-word axis's eligible captions,
for the sample-matched version of the table. `scripts/regen_methods_pick.py`
writes that file and it is not in this repository, so there is no path worth
showing here -- the example used to name one that does not exist.
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from pa_tta import names, predictors                        # noqa: E402
from pa_tta.axes.agreement import AgreementAxis, N_BOOT, N_DRAWS   # noqa: E402
from pa_tta.corpus import CaptionsNotFetched, Corpus, score_paths  # noqa: E402


def _has(effects, i, size):
    try:
        effects.removals(i, size)
        return True
    except KeyError:
        return False



def build(corpus, results_dir, mask_dir, with_content):
    n = corpus.size
    ds = corpus.name
    out = {
        "phi": predictors.GroundTruth("phi"),
        "ntok": predictors.TokenCount("ntok"),
        "loo_post_softmax": predictors.StoredWordScores(
            "loo_post_softmax", f"{results_dir}/eq2occl_{ds}_{n}.json", "eq2_occl_word"),
        "atman_target_only": predictors.StoredTokenScores(
            "atman_target_only", f"{results_dir}/atman_{ds}_{n}.json", "atman_nc"),
        "atman_neighbours": predictors.StoredTokenScores(
            "atman_neighbours", f"{results_dir}/atman_{ds}_{n}.json", "atman"),
        "chefer": predictors.StoredTokenScores(
            "chefer", f"{results_dir}/chefer_{ds}_{n}.json", "chefer"),
        "gradcam_a": predictors.StoredTokenScores(
            "gradcam_a", f"{results_dir}/gradcam_{ds}_{n}.json", "gradcam_a"),
        "gradcam_e": predictors.StoredTokenScores(
            "gradcam_e", f"{results_dir}/gradcam_{ds}_{n}.json", "gradcam_e"),
    }
    mask = predictors.ExplainerMask("audiogenx", mask_dir)
    if mask.available():
        out["audiogenx"] = mask
    if with_content:
        out["content"] = predictors.ContentWord("content")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=("test", "clotho"))
    ap.add_argument("--picks", default=None)
    ap.add_argument("--pos", action="store_true", help="add `content` (needs spaCy)")
    ap.add_argument("--masks", default=None,
                    help="AudioGenX explainer masks; the AudioGenX row is skipped without them")
    ap.add_argument("--size", type=int, default=2,
                    help="score against removals of EXACTLY this many words; "
                         "above 2 needs that size enumerated")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    args = ap.parse_args()

    results = os.path.join(REPO, "results", "scores")
    corpus = Corpus.load(args.dataset, results,
                         os.path.join(REPO, args.picks) if args.picks else None)
    masks = args.masks or os.path.join(
        REPO, "audiogenX", "results", f"{args.dataset}_fast")
    effects = None
    if args.size > 2:
        from pa_tta.groundtruth.effects import RemovalEffects
        p = score_paths(args.dataset, results)
        effects = RemovalEffects.load(p["pairs"], p["triples"], p["removals"])
    axis = AgreementAxis(corpus, effects)
    n_removals = sum(len(axis._targets(i, args.size)[1])
                     for i in corpus.indices
                     if args.size == 2 or _has(effects, i, args.size))
    if args.pos:
        corpus.caption(corpus.indices[0])   # fail now, not after the bootstrap
    preds = build(corpus, results, masks, args.pos)

    print(f"{corpus.name}: {len(corpus.indices)} captions"
          f"{' (eligible set)' if args.picks else ''}, scored against removals of "
          f"exactly {args.size} words ({n_removals:,} of them)")
    if "audiogenx" not in preds:
        print(f"  AudioGenX row skipped: no masks under {masks}")

    draws = {c: axis.random_anchor(c, args.draws, args.size) for c in ("sum", "mean")}
    anchor = {c: float(v.mean()) for c, v in draws.items()}
    d = draws["sum"]
    print(f"\n  rho(random): seed0 {d[0]:+.4f} | mean over {args.draws} draws "
          f"{d.mean():+.4f} (SD {d.std():.4f}, range {d.min():+.4f}..{d.max():+.4f})")

    rho = {n: {c: axis.rho(p, c, args.boot, args.size) for c in ("sum", "mean")}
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
        print(f"  {names.label(name):<38}{cells}{rho[name]['sum'].n:>6}"
              f"{preds[name].unit:>7}")
    print(f"  {names.label('random'):<38}{anchor['sum']:>+10.4f}{0.0:>7.1f}%"
          f"{'':>18}{anchor['mean']:>+10.4f}{0.0:>7.1f}%")
    print("\n  Word-level predictors have no aggregation choice, so their two "
          "columns agree.\n  `sum` hands every token-level predictor a word-length "
          "signal for free; `ntok`\n  measures that signal on its own.")
    return 0


if __name__ == "__main__":
    # `--pos` reads the caption text, which is fetched rather than shipped. A
    # missing input is not a crash, so it gets one line instead of a traceback
    # -- and still a non-zero exit, because the alternative is a table that
    # quietly lacks the `content` row.
    try:
        raise SystemExit(main())
    except CaptionsNotFetched as e:
        print(f"\n{e}", file=sys.stderr)
        raise SystemExit(2)
