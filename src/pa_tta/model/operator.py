"""Removal operators.

Three properties separate the removals compared in this work, and each is a
constructor argument rather than a separate implementation:

    strength   how completely the word goes (x0 complete, x0.1 partial)
    position   whether the mask lands before or after the softmax
    scope      whether words similar to the target go down with it

Before the softmax the remaining words are renormalised and the removed
attention is redistributed; after it the mass simply disappears. That follows
from the position alone, which is why normalisation is never a separate switch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager

import torch

PRE_SOFTMAX, POST_SOFTMAX = "pre_softmax", "post_softmax"
TARGET_ONLY, WITH_NEIGHBOURS = "target_only", "with_neighbours"


class RemovalOperator(ABC):
    position: str
    strength: float
    scope: str = TARGET_ONLY

    @abstractmethod
    @contextmanager
    def applied(self, instance, columns):
        """Yields (condition_tensors, text_mask) with `columns` removed."""

    def __str__(self) -> str:
        return (f"{type(self).__name__}(strength={self.strength}, "
                f"position={self.position}, scope={self.scope})")


class RowDeletion(RemovalOperator):
    """Delete the key/value rows. The word is not down-weighted, it is absent,
    so the softmax never sees it. This is the ground truth's operator."""

    position, strength = PRE_SOFTMAX, 0.0

    @contextmanager
    def applied(self, instance, columns):
        drop = set(columns)
        cond = {k: (e[:, [i for i in range(e.shape[1]) if i not in drop]],
                    m[:, [i for i in range(m.shape[1]) if i not in drop]])
                for k, (e, m) in instance.cond_tensors.items()}
        yield cond, None


class PostSoftmaxMask(RemovalOperator):
    """Multiply the finished attention weights, the one lever the generation path
    exposes. The row no longer sums to one."""

    position, strength = POST_SOFTMAX, 0.0

    @contextmanager
    def applied(self, instance, columns):
        j = int(instance.n_text)
        mask = torch.ones(1, j, device=instance.seq.device)
        mask[0, list(columns)] = 0.0
        yield instance.cond_tensors, mask


class PreSoftmaxScaling(RemovalOperator):
    """AtMan's operator: scale the pre-softmax scores of the target column, and
    of columns whose embedding is close to it when the scope includes
    neighbours (the authors' conceptual suppression)."""

    position = PRE_SOFTMAX

    def __init__(self, strength: float = 0.1, threshold: float = 0.6,
                 scope: str = WITH_NEIGHBOURS):
        self.strength = strength
        self.threshold = threshold
        self.scope = scope

    @contextmanager
    def applied(self, instance, columns):
        from ..methods import atman
        if len(columns) != 1:
            raise ValueError("AtMan suppresses one target column at a time")
        embeddings = instance.cond_tensors["description"][0][0]
        factors = atman.suppression_factors(
            int(instance.n_text), int(columns[0]), embeddings=embeddings,
            factor=self.strength, threshold=self.threshold,
            conceptual=self.scope == WITH_NEIGHBOURS)
        atman.set_factors(factors)
        try:
            yield instance.cond_tensors, None
        finally:
            atman.set_factors(None)
