"""How often a removal hurts more than removing the whole caption.

    D(v) > D(all)

Sizes one to three come from the exhaustive per-subset files; size four comes
from its own enumeration, which stores per-caption counts because |v|/L is
constant within a caption at a fixed size.

Both weightings are always available. `micro` weights every subset equally and
is dominated by long captions, which have far more subsets and remove a smaller
fraction per word; `macro` weights every caption equally. They differ by a
factor of several, so neither is reported alone.
"""

from __future__ import annotations

import glob
import json

import numpy as np


class Contamination:
    def __init__(self, counts: dict):
        # size -> caption index -> (n_contaminated, n_subsets, n_words)
        self._counts = counts

    @property
    def sizes(self) -> list[int]:
        return sorted(self._counts)

    @classmethod
    def from_effects(cls, effects, sizes=(1, 2, 3)) -> "Contamination":
        counts: dict = {}
        for size in sizes:
            per: dict = {}
            for i, d in effects._subsets(size):
                hit, total, _ = per.get(i, (0, 0, effects.n_words(i)))
                per[i] = (hit + (d > effects.full_removal(i)), total + 1,
                          effects.n_words(i))
            counts[size] = per
        return cls(counts)

    @classmethod
    def from_files(cls, pattern: str) -> "Contamination":
        counts: dict = {}
        for path in sorted(glob.glob(pattern)):
            for r in json.load(open(path)):
                counts.setdefault(r["size"], {})[r["index"]] = (
                    r["n_contaminated"], r["n_subsets"], r["L"])
        return cls(counts)

    def merged_with(self, other: "Contamination") -> "Contamination":
        counts = {k: dict(v) for k, v in self._counts.items()}
        for size, per in other._counts.items():
            counts.setdefault(size, {}).update(per)
        return Contamination(counts)

    def _rows(self, size: int, min_words: int = 0, max_words: int = 10 ** 6):
        """Captions strictly longer than `size`. Where a caption has exactly
        `size` words its only removal IS the full removal, so D(v) = D(all) and
        the criterion is undefined rather than unsatisfied; counting those as
        clean deflates the rate."""
        return [(h, n, L) for h, n, L in self._counts[size].values()
                if L > size and min_words <= L <= max_words]

    def micro(self, size: int, **kw) -> float:
        rows = self._rows(size, **kw)
        total = sum(n for _, n, _ in rows)
        return 100 * sum(h for h, _, _ in rows) / total if total else float("nan")

    def macro(self, size: int, **kw) -> float:
        rows = self._rows(size, **kw)
        return 100 * float(np.mean([h / n for h, n, _ in rows])) if rows else float("nan")

    def n_captions(self, size: int, **kw) -> int:
        return len(self._rows(size, **kw))

    def n_subsets(self, size: int, **kw) -> int:
        return sum(n for _, n, _ in self._rows(size, **kw))

    def median_ratio(self, size: int, **kw) -> float:
        rows = self._rows(size, **kw)
        return float(np.median([size / L for _, _, L in rows])) if rows else float("nan")

    def by_ratio(self, bins=((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, 1.))):
        """Bins are half-open on the left. A removal that takes the whole caption
        has D(v) = D(all) identically and is dropped: the criterion is undefined
        there, not satisfied."""
        out = {}
        for lo, hi in bins:
            hit = total = 0
            for size, per in self._counts.items():
                for h, n, L in per.values():
                    if size == L:
                        continue
                    r = size / L
                    if lo < r <= hi:
                        hit += h
                        total += n
            out[(lo, hi)] = (100 * hit / total if total else float("nan"), total)
        return out
