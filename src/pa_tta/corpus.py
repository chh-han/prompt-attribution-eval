"""The exhaustive removal effects for one corpus, as stored.

`d1` in the stored files is phi; the pair records are (j, k, D(j,k), I(j,k)).
Captions with fewer than three words are dropped because a single pair leaves
Spearman undefined.

The caption TEXT is not in those files and not in this repository: it belongs to
the two corpora, whose terms are neither MIT nor the same as each other.
`pa_tta.utils.prepare.captions` rebuilds `data/<corpus>.csv` from upstream and
verifies every caption against a shipped hash. Only the predictors that read
words -- `content` and `ntok` -- need it, so everything else works without it,
and `caption()` says what to run rather than failing on a missing key.
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

from pa_tta import paths

CORPORA = {"test": ("ctxpairs_test_1000_fp32.json", 1000),
           "clotho": ("ctxpairs_clotho_1045_fp32.json", 1045)}
MIN_WORDS = 3

#: Which stored file holds which enumerated size, as globs because the larger
#: sizes were measured in chunks. This lives beside CORPORA because it is the
#: same knowledge: three table scripts used to spell the patterns out, and one
#: of them kept its own copy of the pair filenames, which would have gone on
#: reading a stale file if CORPORA ever changed.
_SCORE_FILES = {
    "pairs": None,                                      # from CORPORA
    "triples": "ctxtriples_{ds}_c*.json",
    "removals": "removals_{ds}_k*_c*.json",
    "size5": "size5_{ds}_c*.json",
    # `curve` is measured on a caption set held FIXED across sizes, so its rates
    # compare like with like where the per-size table's sample shrinks (995 down
    # to 810 as the shorter captions stop admitting a subset). It reaches size 8.
    # It is NOT merged into that table -- pooling it would count those captions
    # twice -- and no shipped table presents it on its own, so the files are
    # here as evidence without a reader. Kept, not dropped: they are the better
    # instrument for the claim that the rate rises smoothly.
    "curve": "curve_{ds}_c*.json",
}


def score_paths(name: str, results_dir: str | None = None) -> dict[str, str]:
    """Absolute paths, one per enumerated source, for `RemovalEffects.load`."""
    if name not in CORPORA:
        raise KeyError(f"unknown corpus {name!r}; known: {sorted(CORPORA)}")
    results_dir = results_dir or paths.SCORES
    out = {"pairs": os.path.join(results_dir, CORPORA[name][0])}
    out.update({k: os.path.join(results_dir, v.format(ds=name))
                for k, v in _SCORE_FILES.items() if v})
    return out


class CaptionsNotFetched(FileNotFoundError):
    """Raised instead of returning nothing, so a table cannot come out short."""


class Corpus:
    def __init__(self, name: str, records: dict, indices: list[int]):
        self.name = name
        self._records = records
        self.indices = indices
        self._captions: dict[int, str] | None = None

    @classmethod
    def load(cls, name: str, results_dir: str | None = None,
             picks: str | None = None) -> "Corpus":
        if name not in CORPORA:
            raise KeyError(f"unknown corpus {name!r}; known: {sorted(CORPORA)}")
        path = os.path.join(results_dir or paths.SCORES, CORPORA[name][0])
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
        """The caption text, from `data/<corpus>.csv`, which is not shipped.

        Loaded on first use, so a table that needs no words never asks for it.
        The count is checked against the corpus size: a short file would drop
        captions from the `content` row without changing anything visible.
        """
        if self._captions is None:
            path = os.path.join(paths.DATA, f"{self.name}.csv")
            if not os.path.exists(path):
                raise CaptionsNotFetched(
                    f"{path} is missing. The caption text belongs to the corpora "
                    "and is not redistributed here; rebuild it with\n"
                    f"    bash scripts/fetch.sh    (or: python -m "
                    f"pa_tta.utils.prepare.captions --dataset {self.name})\n"
                    "Only the `content` and `ntok` predictors need it.")
            with open(path) as fh:
                self._captions = {int(r["index"]): r["caption"]
                                  for r in csv.DictReader(fh)}
            if len(self._captions) != self.size:
                raise ValueError(
                    f"{path} has {len(self._captions)} captions, expected "
                    f"{self.size}; re-run with --force")
        return self._captions[i]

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
