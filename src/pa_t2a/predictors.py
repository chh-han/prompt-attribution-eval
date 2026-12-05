"""Predictors scored on the agreement axis.

Method scores come out per T5 token while the removal effects are per word, so a
token-level predictor needs an aggregation convention and a word-level one does
not. That asymmetry is a result, not a detail: `sum` hands every token-level
predictor a word-length signal for free, which is what the `ntok` control
measures. Both conventions are therefore always carried side by side.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod

import numpy as np

CONVENTIONS = {"sum": np.sum, "mean": np.mean}
HEAD_SPECIAL, TAIL_SPECIAL = 4, 2      # delay-pattern positions, as upstream


class Predictor(ABC):
    unit: str = "word"

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def word_scores(self, corpus, index: int, convention: str) -> np.ndarray | None:
        """Per-word scores, or None when this predictor cannot score the caption."""


class GroundTruth(Predictor):
    def word_scores(self, corpus, index, convention):
        return corpus.phi(index)


class TokenCount(Predictor):
    def word_scores(self, corpus, index, convention):
        return corpus.token_counts(index)


class RandomDraw(Predictor):
    """The attainment denominator, not a method: one uniform draw per word,
    carried through the same pipeline."""

    def __init__(self, name: str, seed: int):
        super().__init__(name)
        self.rng = np.random.default_rng(seed)

    def word_scores(self, corpus, index, convention):
        return self.rng.random(corpus.n_words(index))


class StoredWordScores(Predictor):
    """A predictor that already emits one score per word, so both conventions
    give the same value."""

    def __init__(self, name: str, path: str, field: str):
        super().__init__(name)
        self._by_index = ({r["index"]: r for r in json.load(open(path))}
                          if os.path.exists(path) else {})
        self._field = field

    def word_scores(self, corpus, index, convention):
        rec = self._by_index.get(index)
        if rec is None or len(rec[self._field]) != corpus.n_words(index):
            return None
        return np.asarray(rec[self._field], dtype=float)


class StoredTokenScores(Predictor):
    unit = "token"

    def __init__(self, name: str, path: str, field: str):
        super().__init__(name)
        self._by_index = ({r["index"]: r for r in json.load(open(path))}
                          if os.path.exists(path) else {})
        self._field = field

    def word_scores(self, corpus, index, convention):
        rec = self._by_index.get(index)
        if rec is None:
            return None
        v = np.asarray(rec[self._field], dtype=float)
        cols = corpus.word_columns(index)
        if max(max(c) for c in cols) >= len(v):
            return None
        agg = CONVENTIONS[convention]
        return np.array([agg(v[c]) for c in cols])


class ExplainerMask(Predictor):
    """AudioGenX's learned mask, averaged over audio steps then aggregated to
    words. Missing masks raise: degrading to a smaller sample would change the
    published row without saying so."""

    unit = "token"

    def __init__(self, name: str, mask_dir: str):
        """`mask_dir` is either the explainer's output directory of `<i>.pth`
        files, or one `.npz` packed from it by `pa_t2a.utils.prepare.masks`."""
        super().__init__(name)
        self.mask_dir = mask_dir
        self._packed = None

    def available(self) -> bool:
        if self.mask_dir.endswith(".npz"):
            return os.path.isfile(self.mask_dir)
        return os.path.isdir(self.mask_dir) and bool(os.listdir(self.mask_dir))

    def mask(self, index):
        if self.mask_dir.endswith(".npz"):
            if self._packed is None:
                self._packed = np.load(self.mask_dir)
            key = str(index)
            if key not in self._packed:
                raise FileNotFoundError(
                    f"AudioGenX mask missing: caption {index} in {self.mask_dir}. This "
                    f"row cannot be scored on a subset of the corpus.")
            return self._packed[key].astype(np.float32)
        import torch
        path = os.path.join(self.mask_dir, f"{index}.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"AudioGenX mask missing: {path}. This row cannot be scored on a "
                f"subset of the corpus; supply the masks or drop the predictor.")
        return torch.load(path, map_location="cpu", mmap=True,
                          weights_only=True)["mask"].float().numpy()

    def word_scores(self, corpus, index, convention):
        mask = self.mask(index)
        steps, n_tokens = mask.shape
        cols = corpus.word_columns(index)
        if max(max(c) for c in cols) >= n_tokens:
            return None
        keep = np.ones(steps, dtype=bool)
        keep[:HEAD_SPECIAL] = False
        keep[steps - TAIL_SPECIAL:] = False
        agg = CONVENTIONS[convention]
        return np.array([agg(mask[keep][:, c].mean(0)) for c in cols])


class SpacyModelMissing(RuntimeError):
    """Raised instead of spaCy's own error, which does not say what to run."""


class ContentWord(Predictor):
    """One bit per word: is it a content word. Reads the prompt and nothing else."""

    FUNCTION = {"DET", "ADP", "CCONJ", "SCONJ", "AUX", "PRON", "PART", "PUNCT"}

    def __init__(self, name: str):
        super().__init__(name)
        import spacy
        try:
            self._nlp = spacy.load("en_core_web_sm")
        except OSError as e:                                   # not a PyPI package
            raise SpacyModelMissing(
                "`content` needs spaCy's English model, which pip does not "
                "install:\n    python -m spacy download en_core_web_sm\n"
                "Every other row works without it; drop --pos to skip this one."
            ) from e

    def word_scores(self, corpus, index, convention):
        import re
        caption = corpus.caption(index)
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", caption)]
        doc = self._nlp(caption)
        out = []
        for start, end in spans:
            hit = [t.pos_ for t in doc if t.idx < end and t.idx + len(t.text) > start]
            out.append(0.0 if (hit[0] if hit else "X") in self.FUNCTION else 1.0)
        return np.asarray(out) if len(out) == corpus.n_words(index) else None
