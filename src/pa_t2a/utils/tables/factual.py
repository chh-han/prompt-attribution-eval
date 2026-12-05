"""Print Table 5, the regeneration axis under the factual and counterfactual masks,
and the ladder that locates where its ranking departs from the agreement axis.

CPU only: the per-caption readouts are in `factual_<ds>.json`, written by
`pa_t2a.exp.regeneration.factual_gen` and `factual_eval`.

Table 5 is the mean over captions of the change from the unmasked prompt under the
same five seeds, with its standard error. The CLAP columns read the same audio
with a general-purpose audio encoder instead of PaSST.

The ladder reads the same masks on four steps, changing one factor at a time from
the agreement axis's setting to the regeneration axis's:

    S0  row deletion,      fixed Z,        AudioGen's likelihood
    S1  post-softmax mask, fixed Z,        AudioGen's likelihood      (operator)
    S2  post-softmax mask, regenerated Z', AudioGen's likelihood      (regeneration)
    S3  post-softmax mask, regenerated Z', PaSST, then CLAP           (external reader)

A method reads as an explanation when the change is large under its
counterfactual mask and small under its factual mask, so each step scores a
method by CF - F, and the paired bootstrap compares AtMan with AudioGenX
caption by caption.

    python -m pa_t2a.utils.tables.factual --dataset clotho
    PA_T2A_SCORES=data/redraw python -m pa_t2a.utils.tables.factual --dataset test
"""

import argparse
import json
import os

import numpy as np
from scipy.stats import kendalltau

from pa_t2a import names, paths

TABLE_ROWS = ("seeds", "random", "agx", "atman_nc", "phi", "atman", "chefer",
              "gradcam_e", "gradcam_a")
LOCAL_LABEL = {"seeds": "Seeds only, five seeds", "random": "Random mask"}
PUBLISHED = ("agx", "atman", "chefer", "gradcam_e", "gradcam_a")
STEPS = (("S0  row deletion, fixed Z, AudioGen", "lik_row"),
         ("S1  post-softmax, fixed Z, AudioGen", "lik_post"),
         ("S2  post-softmax, regenerated, AudioGen", "regen_lik"),
         ("S3  post-softmax, regenerated, PaSST KL", "kl"),
         ("S3  post-softmax, regenerated, PaSST Fid", "fid"),
         ("S3  post-softmax, regenerated, PaSST ED", "ed"),
         ("S3  post-softmax, regenerated, CLAP ED", "ed_clap"))
N_BOOT = 4000


def label(stored):
    return LOCAL_LABEL.get(stored) or names.label(names.method(stored))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=("test", "clotho"))
    args = ap.parse_args()
    path = os.path.join(paths.SCORES, f"factual_{args.dataset}.json")
    if not os.path.exists(path):
        raise SystemExit(f"no {os.path.relpath(path, paths.ROOT)}; measure it with "
                         f"pa_t2a.exp.regeneration.factual_gen and factual_eval")
    rows = json.load(open(path))

    def values(arm, metric):
        v = np.array([r["arms"][arm][metric] for r in rows], float)
        if not np.isfinite(v).all():
            raise ValueError(f"non-finite {metric} for {arm}")
        return v

    print(f"{args.dataset} ({os.path.relpath(paths.SCORES, paths.ROOT)}): {len(rows)} captions, "
          f"AudioGenX's mask size median {np.median([r['size'] for r in rows]):.3f} of the "
          f"prompt ({np.median([r['k'] for r in rows]):.0f} tokens)")
    print("\nTable 5 -- change from the unmasked prompt under the same five seeds, "
          "mean over captions (standard error)")
    cols = [(m, k) for m in ("fid", "kl", "ed", "ed_clap") for k in ("F", "CF")]
    head = {"fid": "Fid", "kl": "KL", "ed": "ED", "ed_clap": "ED (CLAP)"}
    print(f"  {'':<26}" + "".join(f"{head[m] + ' ' + k:>18}" for m, k in cols))
    for meth in TABLE_ROWS:
        cells = ""
        for m, k in cols:
            if f"{meth}_{k}" not in rows[0]["arms"]:
                cells += f"{'--':>18}"
                continue
            v = values(f"{meth}_{k}", m)
            cells += f"{v.mean():>10.4f} ({v.std(ddof=1) / np.sqrt(len(v)):.4f})"
        print(f"  {label(meth):<26}{cells}")
    print("  Seeds only regenerates the unmasked prompt under five other seeds; "
          "without a mask\n  there is no counterfactual condition.")

    print("\nLadder -- CF - F, mean over captions; (rank) among the published methods")
    print(f"  {'step':<42}" + "".join(f"{label(m):>18}" for m in PUBLISHED))
    ranks = {}
    for name, metric in STEPS:
        score = {m: values(f"{m}_CF", metric).mean() - values(f"{m}_F", metric).mean()
                 for m in PUBLISHED}
        order = sorted(PUBLISHED, key=lambda m: -score[m])
        ranks[metric] = [order.index(m) + 1 for m in PUBLISHED]
        print(f"  {name:<42}" + "".join(f"{score[m]:>+13.4f} ({order.index(m) + 1})"
                                        for m in PUBLISHED))
    print("\n  AtMan - AudioGenX in CF - F, paired over captions, "
          f"95% bootstrap interval ({N_BOOT} resamples)")
    rng = np.random.default_rng(0)
    for name, metric in STEPS:
        d = ((values("atman_CF", metric) - values("atman_F", metric))
             - (values("agx_CF", metric) - values("agx_F", metric)))
        boot = np.array([rng.choice(d, len(d)).mean() for _ in range(N_BOOT)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lead = "AtMan" if lo > 0 else ("AudioGenX" if hi < 0 else "neither")
        print(f"    {name:<42}{d.mean():>+9.4f}  [{lo:+.4f}, {hi:+.4f}]  ahead: {lead}")
    chain = [m for _, m in STEPS]
    print("\n  Kendall tau between the rankings of consecutive steps")
    for a, b in zip(chain, chain[1:]):
        print(f"    {a:>9} -> {b:<10} {kendalltau(ranks[a], ranks[b])[0]:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
