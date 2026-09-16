"""Exact removal effects and their Mobius expansions.

    D(v)      log-likelihood drop when the words in v are removed
    phi(j)    = D(j)
    I(j,k)    = D(j,k) - D(j) - D(k)
    I(j,k,l)  = D(j,k,l) - sum D(pair) + sum D(single)

    D(j,k,l) = phi(j)+phi(k)+phi(l) + I(j,k)+I(j,l)+I(k,l) + I(j,k,l)

The last line is an identity, so the order-2 residual IS the third-order term --
not a bound on it, and not an estimate. `mobius_residual` checks that on every
enumerated triple; anything above the numerical floor means the stored files
disagree with each other.

Two independent questions live here and can disagree, so they are kept apart:
contamination asks whether f(v) still measures what those words contributed
(criterion: D(v) > D(all)), truncation asks whether stopping at order 2 discards
anything real.
"""

from __future__ import annotations

import glob
import itertools
import json

import numpy as np

from ..stats import Estimate, bootstrap_median


def r_squared(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    total = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / total) if total > 0 else float("nan")


class RemovalEffects:
    """Sizes 1 and 2 from the pairs file; size 3 from the triple chunks."""

    def __init__(self, pairs: dict, triples: dict, larger: dict | None = None):
        self._pairs = pairs
        self._triples = triples
        self._larger = larger or {}      # size -> index -> record with "drops"
        self.indices = [i for i in sorted(set(pairs) & set(triples))
                        if pairs[i]["L"] == triples[i]["L"]]

    @classmethod
    def load(cls, pairs_path: str, triples_glob: str,
             larger_glob: str | None = None) -> "RemovalEffects":
        pairs = {r["index"]: r for r in json.load(open(pairs_path))}
        triples = {}
        for path in sorted(glob.glob(triples_glob)):
            for r in json.load(open(path)):
                triples[r["index"]] = r
        larger: dict = {}
        for path in sorted(glob.glob(larger_glob or "")):
            for r in json.load(open(path)):
                if "drops" in r:
                    larger.setdefault(r["size"], {})[r["index"]] = r
        return cls(pairs, triples, larger)

    @property
    def enumerated_sizes(self) -> list[int]:
        return [1, 2, 3] + sorted(self._larger)

    def removals(self, i: int, size: int):
        """(subset, D(subset)) for every enumerated removal of `size`."""
        if size == 1:
            return [((j,), float(v)) for j, v in enumerate(self.phi(i))]
        if size == 2:
            return [((a, b), float(d)) for a, b, d, _ in self._pairs[i]["pairs"]]
        if size == 3:
            return [((a, b, c), float(d)) for a, b, c, d, _ in self.triples(i)]
        rec = self._larger.get(size, {}).get(i)
        if rec is None:
            raise KeyError(f"size {size} not enumerated for caption {i}")
        combos = itertools.combinations(range(rec["L"]), size)
        return [(v, float(d)) for v, d in zip(combos, rec["drops"])]

    def phi(self, i: int) -> np.ndarray:
        return np.asarray(self._pairs[i]["d1"], dtype=float)

    def pair_effect(self, i: int) -> dict:
        return {(a, b): d for a, b, d, _ in self._pairs[i]["pairs"]}

    def interaction2(self, i: int) -> dict:
        return {(a, b): w for a, b, _, w in self._pairs[i]["pairs"]}

    def triples(self, i: int) -> list:
        return self._triples[i]["triples"]

    def n_words(self, i: int) -> int:
        return self._pairs[i]["L"]

    def full_removal(self, i: int) -> float:
        return self._triples[i]["d_all"]

    def empty_prompt(self, i: int) -> float:
        return self._triples[i]["d_empty"]

    # ---------------------------------------------------------------- expansion

    def expansions(self, i: int):
        """(measured, order-1 prediction, order-2 prediction) for every triple."""
        phi, i2 = self.phi(i), self.interaction2(i)
        measured, first, second = [], [], []
        for a, b, c, d3, _ in self.triples(i):
            measured.append(d3)
            first.append(phi[a] + phi[b] + phi[c])
            second.append(first[-1] + i2[(a, b)] + i2[(a, c)] + i2[(b, c)])
        return measured, first, second

    def mobius_residual(self) -> float:
        """max |D(jkl) - (sum phi + sum I2 + I3)| over every enumerated triple."""
        worst = 0.0
        for i in self.indices:
            phi, i2 = self.phi(i), self.interaction2(i)
            for a, b, c, d3, i3 in self.triples(i):
                lhs = (phi[a] + phi[b] + phi[c]
                       + i2[(a, b)] + i2[(a, c)] + i2[(b, c)] + i3)
                worst = max(worst, abs(d3 - lhs))
        return worst

    def r2_overall(self) -> dict:
        y, p1, p2 = [], [], []
        for i in self.indices:
            m, f, s = self.expansions(i)
            y += m
            p1 += f
            p2 += s
        return {1: r_squared(y, p1), 2: r_squared(y, p2), 3: 1.0}

    def r2_per_caption(self, min_triples: int = 4) -> dict:
        first, second, n = [], [], 0
        for i in self.indices:
            m, f, s = self.expansions(i)
            if len(m) < min_triples:
                continue
            first.append(r_squared(m, f))
            second.append(r_squared(m, s))
            n += 1
        return {1: float(np.median(first)), 2: float(np.median(second)), 3: 1.0, "n": n}

    def magnitudes(self) -> dict:
        phi = np.abs(np.concatenate([self.phi(i) for i in self.indices]))
        i2 = np.abs(np.array([w for i in self.indices
                              for w in self.interaction2(i).values()]))
        i3 = np.abs(np.array([t[4] for i in self.indices for t in self.triples(i)]))
        med = {"phi": float(np.median(phi)), "I2": float(np.median(i2)),
               "I3": float(np.median(i3))}
        med["I2/phi"] = med["I2"] / med["phi"]
        med["I3/phi"] = med["I3"] / med["phi"]
        return med

    # ------------------------------------------------------------ contamination

    def _subsets(self, size: int):
        """(caption, removal effect) for every enumerated subset of `size`."""
        for i in self.indices:
            if size == 1:
                for v in self.phi(i):
                    yield i, float(v)
            elif size == 2:
                for v in self.pair_effect(i).values():
                    yield i, float(v)
            elif size == 3:
                for t in self.triples(i):
                    yield i, float(t[3])
            else:
                raise ValueError(f"size {size} was not enumerated exhaustively")

    def contamination(self, size: int, weighting: str = "micro",
                      min_words: int = 0, reference: str = "all_rows") -> float:
        """Share of subsets that hurt more than removing the whole caption.

        `micro` weights every subset equally and is therefore dominated by long
        captions; `macro` averages the per-caption share. They differ by a factor
        of several, so the weighting is never implicit.
        """
        ref = {"all_rows": self.full_removal, "empty": self.empty_prompt}[reference]
        by_caption: dict[int, list[bool]] = {}
        for i, d in self._subsets(size):
            if self.n_words(i) < min_words:
                continue
            by_caption.setdefault(i, []).append(d > ref(i))
        if not by_caption:
            return float("nan")
        if weighting == "micro":
            flat = [x for v in by_caption.values() for x in v]
            return 100 * float(np.mean(flat))
        if weighting == "macro":
            return 100 * float(np.mean([np.mean(v) for v in by_caption.values()]))
        raise ValueError(f"unknown weighting {weighting!r}")

    def contamination_by_ratio(self, bins=((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, 1.))):
        """Contamination against |v|/L, which is what it actually tracks.
        Bins are half-open on the left, so a subset sitting exactly on a boundary
        falls in the lower bin."""
        out = {}
        for lo, hi in bins:
            hits, total = 0, 0
            for size in (1, 2, 3):
                for i, d in self._subsets(size):
                    ratio = size / self.n_words(i)
                    if lo < ratio <= hi:
                        total += 1
                        hits += d > self.full_removal(i)
            out[(lo, hi)] = (100 * hits / total if total else float("nan"), total)
        return out

    def contamination_by_length(self, size: int = 3,
                                buckets=((3, 7), (8, 9), (10, 11), (12, 14), (15, 99))):
        """The same subsets, split by caption length: |v|=3 out of 8 words is a
        harsher state than |v|=3 out of 20."""
        out = {}
        for lo, hi in buckets:
            hits, total, lengths = 0, 0, []
            for i, d in self._subsets(size):
                L = self.n_words(i)
                if lo <= L <= hi:
                    total += 1
                    lengths.append(L)
                    hits += d > self.full_removal(i)
            out[(lo, hi)] = (100 * hits / total if total else float("nan"), total,
                             size / float(np.mean(lengths)) if lengths else float("nan"))
        return out

    # -------------------------------------------------------------- additivity

    def additive_r2(self, n_boot: int = 2000) -> Estimate:
        """Per-caption R^2 of phi(j)+phi(k) against the measured pair effect."""
        per = []
        for i in self.indices:
            phi, d2 = self.phi(i), self.pair_effect(i)
            y = np.array(list(d2.values()))
            yhat = np.array([phi[a] + phi[b] for a, b in d2])
            if len(y) < 3 or np.var(y) == 0:
                continue
            per.append(r_squared(y, yhat))
        return bootstrap_median(per, n_boot)

    def worked_example(self, i: int, words: tuple[int, int, int]):
        """One triple, expanded — the identity in a form a reader can check."""
        a, b, c = sorted(words)
        phi, i2 = self.phi(i), self.interaction2(i)
        for x, y, z, d3, i3 in self.triples(i):
            if (x, y, z) == (a, b, c):
                first = phi[a] + phi[b] + phi[c]
                second = first + i2[(a, b)] + i2[(a, c)] + i2[(b, c)]
                return {"measured": d3, "order1": first, "order2": second,
                        "order1_error": d3 - first, "order2_error": d3 - second,
                        "I3": i3}
        raise KeyError(f"triple {(a, b, c)} not enumerated for caption {i}")
