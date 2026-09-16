"""The objective the ground truth is built on.

    f(v) = mean over audio steps of log p(z_t | z_<t, U_v)

Teacher-forced against the sequence the original caption generated, classifier-
free guidance applied, delay-pattern padding excluded by the instance's own
validity mask. One implementation: nine scripts used to carry a copy of it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class Likelihood:
    def __init__(self, adapter):
        self.adapter = adapter

    @torch.no_grad()
    def __call__(self, instance, conditions=None, text_mask=None) -> float:
        lm, cfg = self.adapter.lm, self.adapter.cfg
        pair = torch.cat([instance.seq, instance.seq], 0)
        logits, _ = lm(pair, conditions=[],
                       condition_tensors=conditions or instance.cond_tensors,
                       text_mask=text_mask)
        cond, uncond = logits.split(1, 0)
        guided = F.log_softmax((uncond + (cond - uncond) * cfg)[0].float(), dim=-1)
        steps = guided.shape[1]
        picked = guided.gather(-1, instance.tg[:, :steps].unsqueeze(-1)).squeeze(-1)
        return float(picked[instance.valid[:, :steps]].mean())

    def removal_effect(self, instance, operator, columns, baseline: float) -> float:
        """D(v) = f(empty removal) - f(v)."""
        with operator.applied(instance, columns) as (conditions, text_mask):
            return baseline - self(instance, conditions, text_mask)
