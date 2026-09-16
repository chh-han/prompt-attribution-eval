"""The agreement axis: how well a predictor reproduces the exact pair effects.

    rho(m) = median over captions of Spearman(m_j + m_k, D(j,k))
    A(m)   = (rho(m) - rho(random)) / (rho(phi) - rho(random))

The random anchor is averaged over many draws. A single draw is a lottery: its
per-caption spread is wide even though its median sits near zero, and one
realisation moves a method's attainment by several points.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from ..predictors import CONVENTIONS, RandomDraw
from ..stats import Estimate, bootstrap_median

N_BOOT = 2000
N_DRAWS = 200
MIN_PAIRS = 3


class AgreementAxis:
    """Scored against two-word removals by default. Passing `effects` allows the
    same axis to be scored against the exhaustively enumerated three-word
    removals instead, which tests whether the ranking depends on the size the
    ground truth stops at."""

    def __init__(self, corpus, effects=None):
        self.corpus = corpus
        self.effects = effects

    def _targets(self, i, size):
        if size == 2 and self.effects is None:
            return [(p[0], p[1]) for p in self.corpus.pairs(i)], \
                   [p[2] for p in self.corpus.pairs(i)]
        if self.effects is None:
            raise ValueError(f"scoring at size {size} needs the enumerated removals")
        removals = self.effects.removals(i, size)
        return [v for v, _ in removals], [d for _, d in removals]

    def _per_caption(self, predictor, convention, size=2) -> np.ndarray:
        out = []
        for i in self.corpus.indices:
            if size > 2:
                try:
                    self._targets(i, size)
                except KeyError:
                    continue
            m = predictor.word_scores(self.corpus, i, convention)
            if m is None:
                continue
            combos, effects = self._targets(i, size)
            s = np.array([sum(m[j] for j in combo) for combo in combos])
            d = np.array(effects)
            if len(d) < MIN_PAIRS or not np.isfinite(s).all() or np.std(s) == 0:
                continue
            r = spearmanr(s, d).statistic
            if np.isfinite(r):
                out.append(r)
        return np.asarray(out)

    def rho(self, predictor, convention: str, n_boot: int = N_BOOT,
            size: int = 2) -> Estimate:
        if convention not in CONVENTIONS:
            raise KeyError(f"unknown aggregation convention {convention!r}")
        per = self._per_caption(predictor, convention, size)
        if not n_boot:
            return Estimate(len(per), float(np.median(per)), float("nan"), float("nan"))
        return bootstrap_median(per, n_boot)

    def random_anchor(self, convention: str, draws: int = N_DRAWS, size: int = 2):
        """Returns (per-draw rho values). Draw 0 is the single-seed value that
        earlier tables used."""
        return np.asarray([float(np.median(self._per_caption(RandomDraw("random", s),
                                                             convention, size)))
                           for s in range(draws)])

    @staticmethod
    def attainment(rho: float, rho_phi: float, rho_random: float) -> float:
        return (rho - rho_random) / (rho_phi - rho_random)
