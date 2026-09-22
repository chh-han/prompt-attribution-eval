"""The regeneration axis, aggregated from stored per-caption scores.

Scoring needs a GPU and PaSST; aggregation needs neither. Splitting them is what
makes every number in the paper's regeneration tables reproducible from the
committed JSON alone.

CPD comes from the targeted-class file and is already a top-minus-bottom
difference; ED/Fid/KL come from the embedding file, which stores the two removal schemes
separately, so the difference is taken here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .. import names
from ..stats import Estimate, bootstrap_median

N_BOOT = 8000


@dataclass(frozen=True)
class _Entry:
    top_col: int
    bot_col: int
    value: float | None


class RegenerationAxis:
    def __init__(self, cpd, moved, floors, methods):
        self._cpd = cpd          # index -> method -> _Entry
        self._moved = moved      # index -> method -> metric -> _Entry
        self._floors = floors    # metric -> [per-caption floor]
        self._methods = methods

    @classmethod
    def from_results(cls, targeted_path: str, embedding_path: str) -> "RegenerationAxis":
        cpd, moved, floors, methods = {}, {}, {"ed": [], "kl": []}, []

        for row in json.load(open(targeted_path)):
            per = {}
            for stored, rec in row["methods"].items():
                m = names.method(stored)
                if m not in methods:
                    methods.append(m)
                per[m] = _Entry(rec["top_col"], rec["bot_col"], rec["tgt_drop"])
            cpd[row["index"]] = per

        for row in json.load(open(embedding_path)):
            per = {}
            for stored, rec in row["methods"].items():
                m = names.method(stored)
                top, bot = rec["top"], rec["bot"]
                per[m] = {
                    names.metric(k): _Entry(
                        rec["top_col"], rec["bot_col"],
                        None if not (top and bot) else top[k] - bot[k])
                    for k in ("d", "fid", "kl")
                }
            moved[row["index"]] = per
            floors["ed"].append(row["floor_d"])
            floors["kl"].append(row["floor_kl"])

        return cls(cpd, moved, floors, [m for m in names.REGENERATION_ORDER if m in methods])

    @property
    def methods(self) -> list[str]:
        return list(self._methods)

    def _entries(self, metric: str):
        if metric == "cpd":
            return {i: per for i, per in self._cpd.items()}
        return {i: {m: mm[metric] for m, mm in per.items()} for i, per in self._moved.items()}

    def per_method(self, metric: str, method: str) -> Estimate:
        rows = self._entries(metric)
        return bootstrap_median([r[method].value for r in rows.values() if method in r], N_BOOT)

    def contrast(self, metric: str, a: str, b: str) -> Estimate:
        """Paired difference, over the captions where the two methods picked
        differently — where they agree the difference is identically zero and
        would narrow the interval for free."""
        rows = self._entries(metric)
        vals = []
        for r in rows.values():
            if a not in r or b not in r:
                continue
            ea, eb = r[a], r[b]
            if ea.value is None or eb.value is None:
                continue
            if ea.top_col == eb.top_col and ea.bot_col == eb.bot_col:
                continue
            vals.append(ea.value - eb.value)
        return bootstrap_median(vals, N_BOOT)

    def seed_floor(self, metric: str) -> Estimate:
        return bootstrap_median(self._floors[metric], N_BOOT)
