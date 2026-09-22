"""Chefer et al. (ICCV 2021) generic attention explainability, encoder-decoder form.

WHAT MAKES THIS THE METHOD AND NOT A LOOKALIKE
----------------------------------------------
The first attempt summed `ReLU(A * dA)` over layers. That is not Chefer -- the
method's content is the ROLLOUT (`R += cam @ R`) and rule 10, which mixes the
decoder-self and encoder-self relevance into the cross term. The four primitives
below are ported from the authors' DETR generator (vendored in
`reference/chefer/`), and `pa_tta.checks.baseline_equivalence` checks each one
numerically against that file.

    avg_heads                  (grad * cam).clamp(min=0).mean(0)
    handle_residual            eq. 8+9
    apply_self_attention_rules rules 6+7:  R_ss += cam@R_ss ; R_sq += cam@R_sq
    apply_mm_attention_rules   rule 10:    R_ss_n^T @ (cam_sq @ R_qq_n)

OUR MAPPING (DETR's decoder queries -> audio steps, image tokens -> text tokens)

    R_q_q  (T,T)  audio step x audio step, from decoder self-attention
    R_q_i  (T,J)  audio step x TEXT token, from cross-attention -- the output
    R_i_i  (J,J)  text x text

R_i_i IS HELD AT IDENTITY, AND THAT IS THE CORRECT CHOICE HERE, NOT A SHORTCUT.
DETR rolls the encoder's self-attention into R_i_i because it attributes to
encoder INPUT positions. Our attribution unit is the encoder OUTPUT position --
that is exactly what phi ablates (a K/V row) and what the AudioGenX mask
multiplies. Rolling T5's own mixing in would answer a different question, about
T5 input tokens. (audiocraft's conditioner also never exposes those attentions,
so the choice is not merely convenient.) State it; do not hide it.

The per-layer loop order (self rule, then cross rule) follows the reference
generator. The final read-out is ours: DETR takes one query row, we average over
audio steps because phi is a whole-sequence quantity.
"""

from __future__ import annotations

import torch


def avg_heads(cam: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    cam = cam.reshape(-1, cam.shape[-2], cam.shape[-1])
    grad = grad.reshape(-1, grad.shape[-2], grad.shape[-1])
    cam = grad * cam
    return cam.clamp(min=0).mean(dim=0)


def handle_residual(orig_self_attention: torch.Tensor) -> torch.Tensor:
    """eq. 8+9. NOTE the reference asserts the post-subtraction diagonal is >= 0;
    that assert is kept so a violation surfaces instead of silently normalising
    a negative diagonal."""
    self_attention = orig_self_attention.clone()
    diag_idx = range(self_attention.shape[-1])
    self_attention = self_attention - torch.eye(
        self_attention.shape[-1], device=self_attention.device)
    assert self_attention[diag_idx, diag_idx].min() >= 0
    self_attention = self_attention / self_attention.sum(dim=-1, keepdim=True)
    self_attention = self_attention + torch.eye(
        self_attention.shape[-1], device=self_attention.device)
    return self_attention


def apply_self_attention_rules(R_ss: torch.Tensor, R_sq: torch.Tensor,
                               cam_ss: torch.Tensor):
    return torch.matmul(cam_ss, R_ss), torch.matmul(cam_ss, R_sq)


def apply_mm_attention_rules(R_ss, R_qq, cam_sq, apply_normalization=True,
                             apply_self_in_rule_10=True):
    R_ss_normalized = handle_residual(R_ss) if apply_normalization else R_ss
    R_qq_normalized = handle_residual(R_qq) if apply_normalization else R_qq
    R_sq_addition = torch.matmul(R_ss_normalized.t(),
                                 torch.matmul(cam_sq, R_qq_normalized))
    if not apply_self_in_rule_10:
        R_sq_addition = cam_sq
    R_sq_addition[torch.isnan(R_sq_addition)] = 0
    return R_sq_addition


def rule10_with_identity_encoder(R_ss, cam_sq, apply_normalization=True):
    """Rule 10 when R_i_i is exactly the identity.

    The reference's `handle_residual` computes (R - I) / rowsum(R - I) + I. At
    R = I the numerator is 0 and so is the row sum, giving 0/0 -> NaN, which
    rule 10 then maps to 0 -- silently deleting the ENTIRE cross term. The
    limit is plainly I (there is no non-residual part to renormalise), so that
    is what is used here. `pa_tta.checks.baseline_equivalence` pins this against
    the reference function on a non-degenerate R_qq, where both must agree.
    """
    R_ss_n = handle_residual(R_ss) if apply_normalization else R_ss
    out = torch.matmul(R_ss_n.t(), cam_sq)          # ... @ I
    out[torch.isnan(out)] = 0
    return out


def relevance(self_cams, cross_cams, normalize=True, self_in_rule_10=True):
    """self_cams/cross_cams: per-layer head-averaged cams, (T,T) and (T,J).
    Returns R_q_i (T,J)."""
    T = self_cams[0].shape[-1]
    J = cross_cams[0].shape[-1]
    dev = self_cams[0].device
    R_q_q = torch.eye(T, device=dev)
    R_q_i = torch.zeros(T, J, device=dev)
    R_i_i = torch.eye(J, device=dev)          # see the module docstring
    for cam_ss, cam_sq in zip(self_cams, cross_cams):
        add_qq, add_qi = apply_self_attention_rules(R_q_q, R_q_i, cam_ss)
        R_q_q = R_q_q + add_qq
        R_q_i = R_q_i + add_qi
        R_q_i = R_q_i + (cam_sq if not self_in_rule_10
                         else rule10_with_identity_encoder(R_q_q, cam_sq, normalize))
    return R_q_i


# ------------------------------------------------------------------ capture
def capture_attention():
    """Context manager yielding {'self': [...], 'cross': [...]} of retained
    attention tensors, in layer order.

    Upstream's own `save_attn` cannot be used for the self branch: for
    non-cross-attention it stores only the LAST key column
    (`attn[:b//2, :, :, -1:]`), and the rollout needs the full (T,T).
    """
    import contextlib

    import audiocraft.utils.attention as A
    import audiocraft.modules.transformer as Tm

    @contextlib.contextmanager
    def ctx():
        orig = A.scaled_dot_product_attention
        store = {"self": [], "cross": []}

        def patched(query, key, value, attn_mask=None, dropout_p=0.0,
                    is_causal=False, scale=None, is_training=False, text_mask=None):
            out, w = orig(query, key, value, attn_mask, dropout_p, is_causal,
                          scale, is_training, text_mask)
            if w.requires_grad:
                w.retain_grad()
            store["self" if is_causal else "cross"].append(w)
            return out, w

        A.scaled_dot_product_attention = patched
        if hasattr(Tm, "scaled_dot_product_attention"):
            Tm.scaled_dot_product_attention = patched
        try:
            yield store
        finally:
            A.scaled_dot_product_attention = orig
            if hasattr(Tm, "scaled_dot_product_attention"):
                Tm.scaled_dot_product_attention = orig

    return ctx()
