"""The narrow contract between the model-agnostic JoPA core and any model.

See PHASE2_DESIGN.md §1. The core owns ALL of the algorithm's math (geometric-
mean objective, gradient-init sign, swap search, the §10 bookkeeping fix). A
model contributes exactly ONE piece of model-specific math: given a mask over
the maskable (prompt/caption) tokens, the per-target-token log-probability of
reproducing the fixed output y. Everything the core does derives from that.

Consequence for traceability: a wrong attribution on a new model is almost
certainly inside that one method (`reproduction_logprobs`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Instance:
    """Opaque per-prompt state produced by an adapter's `prepare()` and passed
    back to the adapter by the core. The core never inspects its internals
    (only calls `n_maskable`/`reproduction_logprobs`/`decode_maskable`). Adapters
    subclass this with whatever tensors/ids they need."""


class AttributionModel(ABC):
    @abstractmethod
    def prepare(self, prompt) -> Instance:
        """Tokenize the prompt, generate/fix the target y, and build the frozen
        context needed for teacher-forced scoring. Returns an Instance."""

    @abstractmethod
    def n_maskable(self, inst: Instance) -> int:
        """Number of maskable tokens (the attribution search space size)."""

    @abstractmethod
    def loss(self, inst: Instance, mask: torch.Tensor) -> torch.Tensor:
        """THE core objective. A differentiable SCALAR where LOWER means the
        masked tokens were MORE important, and loss(mask=ones) is the baseline.

        mask: float tensor [n_maskable] (may require grad). The search minimizes
        this; the reported ratio is loss(final_mask) / loss(ones).

          - likelihood adapters (LLaMA): loss = geometric-mean reproduction
            probability of the fixed y (baseline = its unmasked value).
          - latent adapters (MusicGen, AudioGenX-style): loss = cosine similarity
            between the full-text cross-attention latent and the masked-text
            latent (baseline = 1.0); masking important text drops the cosine.

        See PHASE2_DESIGN.md §1 and MUSICGEN_FINDINGS.md.
        """

    def reproduction_logprobs(self, inst: Instance, mask: torch.Tensor) -> torch.Tensor:
        """THE only model-specific math.

        Args:
          inst: from `prepare`.
          mask: float tensor of shape [n_maskable]. Entry m_i scales the i-th
                maskable token's input embedding (1 = keep, 0 = remove). May
                carry requires_grad=True (the core backprops through it for the
                gradient-guided init).

        Returns:
          Tensor of shape [T] = per-target-token log p(y_t | prompt whose maskable
          embeddings are scaled by `mask`), teacher-forced on the fixed y.
          MUST be differentiable wrt `mask`. The core turns this into the
          geometric-mean reproduction probability and its gradient — never
          length-sum the log-probs here (see JOPA_AUDIT.md §3).

        Optional helper for likelihood adapters (LLaMA uses it to define `loss`
        and to feed JoPA's exact metric evaluation); latent adapters may skip it.
        """
        raise NotImplementedError

    @abstractmethod
    def decode_maskable(self, inst: Instance, idx: list[int]) -> list[str]:
        """Human-readable tokens at the given maskable indices (for labeling /
        inspection). Not used by the search itself."""
