"""Grad-CAM on attention (-a) and on the text embedding (-e), for AudioGen.

WHY THIS IS NOT THE `grad` COLUMN WE ALREADY HAD
------------------------------------------------
`baselines_attn.py` reports `+dL/dm`, which by the identity in that file equals
`sum over ALL layers, heads and query steps of A * dA` -- elementwise, signed,
every layer. Grad-CAM is a different estimator (reference:
`baselines/ViT/ViT_explanation_generator.py::generate_cam_attn`, vendored in
`reference/gradcam/`):

    grad = last_layer.attn_gradients                  # LAST layer only
    alpha = grad.mean over the spatial index          # one scalar PER HEAD
    cam  = (A * alpha).mean(heads).clamp(min=0)       # weight, pool, ReLU
    cam  = (cam - min) / (max - min)                  # min-max

Three things differ: one layer instead of 48, a globally pooled alpha instead of
an elementwise product, and ReLU + rescaling. So it gets its own row and its own
equivalence test rather than being renamed from `grad`.

THE ONE GENERALISATION, STATED
------------------------------
ViT reads the CLS query row (`cam[0, :, 0, 1:]`). Our decoder has no CLS: every
audio step is a query. The faithful generalisation keeps alpha a global average
of the gradient -- now over (query, key) instead of (h, w) -- and averages the
resulting map over query steps at the end. On a single query row this reduces
EXACTLY to the reference, which is what the equivalence test pins.

Grad-CAM-e applies the same recipe one level down, to the text embeddings that
feed cross-attention (AudioGenX's -e variant): alpha_d is the gradient pooled
over text tokens, and the score for token j is ReLU(sum_d alpha_d * e[j,d]).
"""

from __future__ import annotations

import torch


def cam_from_attention(A: torch.Tensor, dA: torch.Tensor,
                       normalize: bool = True) -> torch.Tensor:
    """A, dA: (H, Q, K) from the LAST cross-attention layer -> (K,) per key.

    On Q == 1 this is `generate_cam_attn` line for line.
    """
    alpha = dA.mean(dim=tuple(range(1, dA.dim())), keepdim=True)   # (H,1,1)
    cam = (A * alpha).mean(0).clamp(min=0)                         # (Q,K)
    if normalize:
        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo) if (hi - lo) > 0 else cam * 0
    return cam.mean(0) if cam.dim() > 1 else cam                   # pool queries


def cam_from_embedding(E: torch.Tensor, dE: torch.Tensor,
                       normalize: bool = True) -> torch.Tensor:
    """E, dE: (J, D) text embeddings and their gradient -> (J,).

    Grad-CAM's alpha is the gradient globally pooled over the spatial index; here
    that index is the text token, leaving one weight per feature channel.
    """
    alpha = dE.mean(0)                       # (D,)
    cam = (E * alpha).sum(-1).clamp(min=0)   # (J,)
    if normalize:
        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo) if (hi - lo) > 0 else cam * 0
    return cam
