"""Bootstrap estimates. Every interval in the paper is a percentile bootstrap of
the median over captions, and the draw count differs by axis (8000 on the
regeneration axis, 2000 on the agreement axis), so it is always explicit here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    n: int
    median: float
    lo: float
    hi: float

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0

    def __str__(self) -> str:
        return f"{self.median:+.4f} [{self.lo:+.4f},{self.hi:+.4f}] (n={self.n})"


def bootstrap_median(values, n_boot: int, seed: int = 0) -> Estimate:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return Estimate(len(v), float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = np.median(rng.choice(v, (n_boot, len(v))), axis=1)
    return Estimate(len(v), float(np.median(v)),
                    float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))
