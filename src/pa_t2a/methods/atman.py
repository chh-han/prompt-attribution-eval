"""AtMan (Deiseroth et al., NeurIPS 2023) for AudioGen's cross-attention.

FAITHFULNESS IS THE POINT
-------------------------
An earlier attempt called "AtMan" was post-softmax zeroing of one token. That is
NOT AtMan -- it differs in three ways (no renormalisation, full removal instead
of a factor, no conceptual suppression), so its number could not be reported
under that name. This module ports the reference implementation
(github.com/Aleph-Alpha-Research/AtMan, vendored in `reference/atman/`) and
`pa_t2a.checks.baseline_equivalence` checks it numerically against those files
on synthetic tensors. Only what passes goes in a table.

THE OPERATOR  (`manipulate_attention.py`, multiplicative=True, the default)

    S <- S - min_keys(S)          per (batch, head, query) row: make it non-negative
    S <- S * F                    F[..., j] = suppression factor for key j
    S <- masked_fill(~causal, -1e4)

then the usual softmax. The row shift is what keeps a negative score from
FLIPPING sign under multiplication, and it is why the method is well defined at
all; softmax is shift-invariant so the shift alone changes nothing.

WHY IT TRANSFERS TO OUR SETTING EXACTLY
---------------------------------------
Reference manipulates `Q K^T` and divides by sqrt(d) afterwards; audiocraft hands
us scores with the scale already folded in. Both operations are linear, so with
c = 1/sqrt(d)

    reference:  ((S - min S) * F) * c
    ours:       (cS - min(cS)) * F  =  c * ((S - min S) * F)

-- the same tensor. Only the ORDER differs, and the scale appears exactly once in
both paths. `test_order_of_the_global_scale_does_not_matter` pins this, so
applying the operator downstream is the method itself, not an approximation.

Our cross-attention has no causal mask over the text keys, so the masked_fill
step is a no-op here (all keys are visible to every audio step).

DEFAULTS ARE THE REFERENCE'S
    suppression_factor = 0.1        (partial, not removal)
    conceptual_suppression_threshold = 0.6
    modify_suppression_factor_based_on_cossim = True
"""

from __future__ import annotations

import torch

from pa_t2a import paths

SUPPRESSION_FACTOR = 0.1
COSSIM_THRESHOLD = 0.6


def atman_scores(scores: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    """Reference operator. `scores` (B,H,T,J) pre-softmax, `factors` (B,1,1,J)."""
    s = scores - scores.min(-1).values.unsqueeze(-1)
    return s * factors


def similarity_matrix(embeddings: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Cosine similarity between prompt token embeddings -- `get_similarity_matrix`."""
    a = embeddings.float()
    n = a.norm(dim=1)[:, None]
    a = a / torch.max(n, eps * torch.ones_like(n))
    return (a @ a.transpose(0, 1)).clip(-1, 1)


def neighbour_factor(suppression_factor: float, cosine_similarity: float,
                     modify_by_cossim: bool = True) -> float:
    """`get_suppression_factor_from_cosine_similarity`, verbatim in behaviour."""
    if not modify_by_cossim:
        return float(suppression_factor)
    if 0 <= cosine_similarity <= 1.0:
        return float((1 - suppression_factor) * (1 - cosine_similarity) + suppression_factor)
    return 1.0


def suppression_factors(J: int, target: int, embeddings: torch.Tensor | None = None,
                        factor: float = SUPPRESSION_FACTOR,
                        threshold: float = COSSIM_THRESHOLD,
                        modify_by_cossim: bool = True,
                        conceptual: bool = True) -> torch.Tensor:
    """(J,) per-key factors: 1 everywhere, `factor` at `target`, and -- when
    conceptual suppression is on -- a cossim-derived factor at every key whose
    embedding similarity to `target` is >= threshold (the target itself excluded,
    exactly as `ConceptualSuppression.modify_configs` does)."""
    f = torch.ones(J)
    f[target] = factor
    if conceptual and embeddings is not None:
        sim = similarity_matrix(embeddings)[target]
        for j in (sim >= threshold).nonzero().view(-1).tolist():
            if j == target:
                continue
            f[j] = neighbour_factor(factor, float(sim[j]), modify_by_cossim)
    return f


# ----------------------------------------------------------------- the hook
_STATE = {"factors": None}


def set_factors(f):
    """(J,) tensor -> applied to the CONDITIONAL branch's cross-attention keys.
    None disables. The hook is a no-op when every factor is 1."""
    _STATE["factors"] = f


def install_atman_hook():
    """Apply the AtMan operator pre-softmax inside audiocraft's own SDPA.

    Patched at the module audiocraft imports it from, so both the self- and
    cross-attention calls route through it; we act only on CROSS-attention,
    identified by `is_causal=False` (the causal shim makes self-attention pass
    is_causal=True) AND a key length equal to len(factors). Self-attention over
    audio can never satisfy the second condition for a real caption.

    Only the conditional half of the CFG batch is touched -- the same half
    `text_mask` acts on (attention.py multiplies `attn_weight[:B]`).
    """
    import audiocraft.utils.attention as A
    if getattr(A, "_ATMAN_PATCHED", False):
        return
    orig = A.scaled_dot_product_attention

    def patched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                scale=None, is_training=False, text_mask=None):
        f = _STATE["factors"]
        if f is None or is_causal or key.shape[-2] != f.shape[-1]:
            return orig(query, key, value, attn_mask, dropout_p, is_causal, scale,
                        is_training, text_mask)
        import math
        sf = 1 / math.sqrt(query.size(-1)) if scale is None else scale
        w = (query @ key.transpose(-2, -1)) * sf
        B = w.shape[0] // (1 if is_training else 2)
        fac = f.to(w.device, w.dtype).view(1, 1, 1, -1)
        w = torch.cat([atman_scores(w[:B], fac), w[B:]], dim=0)
        w = torch.softmax(w, dim=-1)
        if text_mask is not None:
            w = torch.cat([w[:B] * text_mask.unsqueeze(1).unsqueeze(2), w[B:]], 0)
        return w @ value, w

    A.scaled_dot_product_attention = patched
    A._ATMAN_PATCHED = True
    # transformer.py did `from ..utils.attention import scaled_dot_product_attention`
    import audiocraft.modules.transformer as T
    if hasattr(T, "scaled_dot_product_attention"):
        T.scaled_dot_product_attention = patched
