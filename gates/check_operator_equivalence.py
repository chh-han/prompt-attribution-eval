"""The refactor must not move a number: new module vs. the code that produced
the published results, on the same captions, bit for bit.

Checks phi under row deletion (the ground truth's operator), the post-softmax
mask (the LOO reference point), and AtMan's pre-softmax scaling in both scopes.
Any non-zero difference fails.

    python gates/check_operator_equivalence.py --dataset test --limit 10
"""

import argparse
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from pa_tta.methods import atman                                   # noqa: E402
from pa_tta.model.likelihood import Likelihood                     # noqa: E402
from pa_tta.model.operator import (PostSoftmaxMask, PreSoftmaxScaling,  # noqa: E402
                                   RowDeletion, TARGET_ONLY, WITH_NEIGHBOURS)


def legacy_score(adapter, instance, conditions=None, text_mask=None) -> float:
    """Verbatim from the scripts that produced the published numbers."""
    with torch.no_grad():
        s2 = torch.cat([instance.seq, instance.seq], 0)
        lg, _ = adapter.lm(s2, conditions=[],
                           condition_tensors=conditions or instance.cond_tensors,
                           text_mask=text_mask)
        c, u = lg.split(1, 0)
        lp = F.log_softmax((u + (c - u) * adapter.cfg)[0].float(), dim=-1)
        S = lp.shape[1]
        t = lp.gather(-1, instance.tg[:, :S].unsqueeze(-1)).squeeze(-1)
        return float(t[instance.valid[:, :S]].mean())


def legacy_drop_rows(cond, idx):
    s = set(idx)
    return {k: (e[:, [i for i in range(e.shape[1]) if i not in s]],
                m[:, [i for i in range(m.shape[1]) if i not in s]])
            for k, (e, m) in cond.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    from pa_tta.adapters.audiogen import AudioGenAdapter
    data = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data, "sequences.pt"), map_location="cpu")

    adapter = AudioGenAdapter()
    adapter.lm.eval()
    adapter.lm.float()
    atman.install_atman_hook()
    f = Likelihood(adapter)

    worst = {"baseline": 0.0, "row_deletion": 0.0, "post_softmax": 0.0,
             "atman_target_only": 0.0, "atman_neighbours": 0.0}
    checked = 0

    for ci in range(min(args.limit, len(captions))):
        inst = adapter.prepare(captions[ci], sequence=sequences[ci])
        j = int(inst.n_text)
        worst["baseline"] = max(worst["baseline"],
                                abs(f(inst) - legacy_score(adapter, inst)))
        for col in range(j):
            with RowDeletion().applied(inst, [col]) as (cond, mask):
                new = f(inst, cond, mask)
            old = legacy_score(adapter, inst,
                               conditions=legacy_drop_rows(inst.cond_tensors, [col]))
            worst["row_deletion"] = max(worst["row_deletion"], abs(new - old))

            with PostSoftmaxMask().applied(inst, [col]) as (cond, mask):
                new = f(inst, cond, mask)
            legacy_mask = torch.ones(1, j, device=inst.seq.device)
            legacy_mask[0, col] = 0.0
            old = legacy_score(adapter, inst, text_mask=legacy_mask)
            worst["post_softmax"] = max(worst["post_softmax"], abs(new - old))

            embeddings = inst.cond_tensors["description"][0][0]
            for scope, key, conceptual in ((TARGET_ONLY, "atman_target_only", False),
                                           (WITH_NEIGHBOURS, "atman_neighbours", True)):
                with PreSoftmaxScaling(scope=scope).applied(inst, [col]) as (cond, mask):
                    new = f(inst, cond, mask)
                atman.set_factors(atman.suppression_factors(
                    j, col, embeddings=embeddings, factor=0.1, threshold=0.6,
                    conceptual=conceptual))
                old = legacy_score(adapter, inst)
                atman.set_factors(None)
                worst[key] = max(worst[key], abs(new - old))
            checked += 1

    print(f"\ncaptions={min(args.limit, len(captions))}  columns checked={checked}")
    for k, v in worst.items():
        print(f"  {k:<20} max |new - legacy| = {v:.3e}   {'PASS' if v == 0.0 else 'FAIL'}")
    return 0 if all(v == 0.0 for v in worst.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
