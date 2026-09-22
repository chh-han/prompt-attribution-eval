"""How small an interaction can we resolve? The numerical floor under I(j,k).

WHY THIS GATES THE ADDITIVITY CLAIM
-----------------------------------
I(j,k) = d(j,k) - d(j) - d(k) is a difference of quantities that are themselves
differences of ~1e-3. If the forward's own reproducibility is worse than the |I|
we measure, then "attribution is approximately additive" is indistinguishable
from "our arithmetic cannot see the interaction" -- and this repository has a
standing rule that a decay/absence claim needs its floor measured first.

THE PROBE
---------
    repeat   call the identical forward twice        -> determinism
    batch    run the SAME conditional pair inside a batch of 4 instead of 2
             -> the matmul shapes change, so cuBLAS may pick a different kernel
                and reduce in a different order. This is the floor that matters,
                because f({j}) and f({j,k}) are computed at widths J-1 and J-2:
                they NEVER share a kernel shape, and I(j,k) is their difference.

    order    (RETRACTED, was: drop [j,k] vs [k,j]) -- vacuous. `drop_rows` builds
             the surviving index list by scanning range(J) in ascending order, so
             both calls construct the IDENTICAL tensor. It measured a repeat, not
             a path. Reported as 0.000e+00 in the first run and that 0 meant
             nothing.

Any nonzero spread is numerical noise. The floor is what |I| has to clear.

    python scripts/ctxcite_noise_floor.py --dataset test --limit 5 [--fp32]
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    if args.fp32:
        ad.lm.float()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")

    def score(inst, cond, reps=1):
        """reps=2 runs the same conditional pair inside a batch of 4."""
        seq2 = torch.cat([inst.seq] * (2 * reps), dim=0)
        if reps > 1:
            cond = {k: (e.repeat(reps, 1, 1), m.repeat(reps, 1)) for k, (e, m) in cond.items()}
        import contextlib
        with (contextlib.nullcontext() if args.fp32 else ad.explainer.autocast):
            lg, _ = ad.lm(seq2, conditions=[], condition_tensors=cond, text_mask=None)
        lg = lg[:2]
        c, u = lg.split(1, dim=0)
        lp = F.log_softmax((u + (c - u) * ad.cfg)[0].float(), dim=-1)
        S = lp.shape[1]
        t = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)
        return float(t[inst.valid[:, :S]].mean())

    def drop_rows(cond, idx):
        s = set(idx)
        return {k: (e[:, [i for i in range(e.shape[1]) if i not in s]],
                    m[:, [i for i in range(m.shape[1]) if i not in s]])
                for k, (e, m) in cond.items()}

    reps, batches, d_scale = [], [], []
    for ci in range(min(args.limit, len(captions))):
        cap = captions[ci]
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap)]
        inst = ad.prepare(cap, sequence=sequences[ci])
        enc = tok(cap, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        if len(offs) != inst.cond_tensors["description"][0].shape[1]:
            continue
        cols = [[i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
                for s, e in spans]
        f0 = score(inst, inst.cond_tensors)

        # repeat the identical call
        reps.append(abs(score(inst, inst.cond_tensors) - f0))
        batches.append(abs(score(inst, inst.cond_tensors, reps=2) - f0))
        for j in range(min(4, len(cols))):
            for k in range(j + 1, min(5, len(cols))):
                cond_jk = drop_rows(inst.cond_tensors, cols[j] + cols[k])
                a = score(inst, cond_jk)
                b = score(inst, cond_jk, reps=2)     # same math, other kernel shape
                batches.append(abs(a - b))
                d_scale.append(abs(f0 - a))
        print(f"  [{ci}] L={len(cols)} done", flush=True)

    r, o, s = np.array(reps), np.array(batches), np.array(d_scale)
    print(f"\n{'=' * 70}\nNUMERICAL FLOOR   n_repeat={len(r)}  n_batch={len(o)}")
    print(f"  identical call, |delta|      max={r.max():.3e}  mean={r.mean():.3e}")
    print(f"  batch 2 vs batch 4           max={o.max():.3e}  mean={o.mean():.3e}")
    print(f"  typical |d(j,k)| for scale   median={np.median(s):.5f}")
    floor = max(r.max(), o.max())
    print(f"\n  FLOOR (max of the two)       {floor:.3e}")
    print(f"  |I| must clear ~{3 * floor:.3e} (3x floor) to be a real interaction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
