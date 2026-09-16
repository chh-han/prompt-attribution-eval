"""The exhaustive removal effects for one corpus, as stored.

`d1` in the stored files is phi; the pair records are (j, k, D(j,k), I(j,k)).
Captions with fewer than three words are dropped because a single pair leaves
Spearman undefined.
"""

from __future__ import annotations

import json
import os

import numpy as np

CORPORA = {"test": ("ctxpairs_test_1000_fp32.json", 1000),
           "clotho": ("ctxpairs_clotho_1045_fp32.json", 1045)}
MIN_WORDS = 3


class Corpus:
    def __init__(self, name: str, records: dict, indices: list[int]):
        self.name = name
        self._records = records
        self.indices = indices

    @classmethod
    def load(cls, name: str, results_dir: str, picks: str | None = None) -> "Corpus":
        if name not in CORPORA:
            raise KeyError(f"unknown corpus {name!r}; known: {sorted(CORPORA)}")
        path = os.path.join(results_dir, CORPORA[name][0])
        records = {r["index"]: r for r in json.load(open(path))}
        idx = sorted(records)
        if picks:
            keep = {p["index"] for p in json.load(open(picks))}
            idx = [i for i in idx if i in keep]
        idx = [i for i in idx if records[i]["L"] >= MIN_WORDS]
        return cls(name, records, idx)

    @property
    def size(self) -> int:
        return CORPORA[self.name][1]

    def caption(self, i: int) -> str:
        return self._records[i]["caption"]

    def n_words(self, i: int) -> int:
        return self._records[i]["L"]

    def pairs(self, i: int) -> list:
        return self._records[i]["pairs"]

    def n_pairs(self) -> int:
        return sum(len(self.pairs(i)) for i in self.indices)

    def phi(self, i: int) -> np.ndarray:
        return np.asarray(self._records[i]["d1"], dtype=float)

    def token_counts(self, i: int) -> np.ndarray:
        return np.asarray(self._records[i]["ntok"], dtype=float)

    def word_columns(self, i: int) -> list[list[int]]:
        """Contiguous T5 token columns per word."""
        out, offset = [], 0
        for n in self._records[i]["ntok"]:
            out.append(list(range(offset, offset + n)))
            offset += n
        return out
