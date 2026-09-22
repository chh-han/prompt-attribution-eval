"""Invariants for the ContextCite port -- catches a flipped sign or a dead knob.

WHY: `scripts/contextcite_loo.py` produces smooth, plausible numbers whether or
not the sign is right and whether or not the ablation actually reaches the
model. Both failure modes are silent, so they are asserted here instead of
argued. Same posture as agx/backend.py's --verify.

CHECKS
------
1. determinism            two identical forwards agree bit-for-bit
2. FULL ablation hurts    f(empty text) < f(full caption)          [sign anchor]
3. wrong caption hurts    f(other caption) < f(full caption)       [sign anchor]
4. (RETRACTED -- was "every single-word LOO drop < the full-ablation drop".
   That is NOT an invariant and asserting it was the bug: removal is not
   subadditive. Deleting ONE word leaves a mangled prompt, which the model can
   fit worse than NO prompt at all, and CFG multiplies the (cond - uncond)
   difference by 3 so a confidently-wrong condition is amplified. The same
   output measures it directly -- a WRONG caption hurts ~2x more than an EMPTY
   one -- so the ordering the assert demanded is contradicted by the run's own
   sign anchors. It is now REPORTED as a diagnostic, not asserted.)
5. B touches ONLY cond    dropping rows leaves the CFG null branch identical
6. B is not a no-op       dropping a content word moves the conditional logits
7. A == B when nothing    removing zero words gives exactly f(full) in both arms
8. content > function     mean LOO(content) > mean LOO(function words)

Check 2/3 are the sign anchors: if the implementation had `f - f0` instead of
`f0 - f`, they would come out NEGATIVE and this script fails.

    python scripts/contextcite_verify.py --dataset test --limit 20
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

STOP = set("a an the of and or but while with in on at to for from is are was were "
           "be been being as by that this it its into over under after before during "
           "than then so very".split())


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")

    def raw(inst, cond):
        seq2 = torch.cat([inst.seq, inst.seq], dim=0)
        with ad.explainer.autocast:
            lg, _ = ad.lm(seq2, conditions=[], condition_tensors=cond, text_mask=None)
        return lg

    def score(inst, cond):
        lg = raw(inst, cond)
        c, u = lg.split(1, dim=0)
        lp = F.log_softmax((u + (c - u) * ad.cfg)[0].float(), dim=-1)
        S = lp.shape[1]
        tgt = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)
        return float(tgt[inst.valid[:, :S]].mean())

    def drop_rows(cond, idx):
        s = set(idx)
        return {k: (e[:, [i for i in range(e.shape[1]) if i not in s]],
                    m[:, [i for i in range(m.shape[1]) if i not in s]])
                for k, (e, m) in cond.items()}

    fails, n = [], min(args.limit, len(captions))
    agg = {"full": [], "other": [], "loo_max": [], "content": [], "function": [],
           "over_full": []}
    for ci in range(n):
        cap = captions[ci]
        inst = ad.prepare(cap, sequence=sequences[ci])
        f0 = score(inst, inst.cond_tensors)

        if ci == 0:  # 1. determinism
            if score(inst, inst.cond_tensors) != f0:
                fails.append("1 determinism: two identical forwards disagree")

        # 2. full ablation  (empty description, re-encoded)
        f_empty = score(ad.prepare("", sequence=sequences[ci]),
                        ad.prepare("", sequence=sequences[ci]).cond_tensors)
        agg["full"].append(f0 - f_empty)
        if f_empty >= f0:
            fails.append(f"2 [{ci}] empty text does NOT hurt: f0={f0:.4f} f_empty={f_empty:.4f}")

        # 3. wrong caption
        other = captions[(ci + 500) % len(captions)]
        inst_o = ad.prepare(other, sequence=sequences[ci])
        f_other = score(inst_o, inst_o.cond_tensors)
        agg["other"].append(f0 - f_other)
        if f_other >= f0:
            fails.append(f"3 [{ci}] a DIFFERENT caption does not hurt: {f0:.4f} vs {f_other:.4f}")

        # per-word LOO, arm B
        enc = tok(cap, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        loo = []
        for m in re.finditer(r"\S+", cap):
            s, e = m.start(), m.end()
            idx = [i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
            if not idx:
                continue
            d = f0 - score(inst, drop_rows(inst.cond_tensors, idx))
            loo.append(d)
            w = re.sub(r"[^a-z]", "", m.group(0).lower())
            agg["function" if w in STOP else "content"].append(d)
        if loo:
            agg["loo_max"].append(max(loo))
            # 4. DIAGNOSTIC, not an assertion (see the docstring): how often does
            # deleting ONE word hurt more than deleting the whole caption?
            agg["over_full"].extend([d > (f0 - f_empty) + 1e-6 for d in loo])

        if ci == 0:
            # 5. B leaves the CFG null branch alone
            base, drop = raw(inst, inst.cond_tensors), raw(inst, drop_rows(inst.cond_tensors, [1]))
            d_uncond = float((base[1] - drop[1]).abs().max())
            d_cond = float((base[0] - drop[0]).abs().max())
            print(f"  null-branch delta = {d_uncond:.3e}   conditional delta = {d_cond:.3e}")
            if d_uncond > 1e-4:
                fails.append(f"5 dropping a row moved the NULL branch by {d_uncond:.3e}")
            # 6. and it is not a no-op on the conditional side
            if d_cond < 1e-4:
                fails.append(f"6 dropping a row did NOTHING to the conditional branch")
            # 7. removing nothing == f(full), both arms
            if abs(score(inst, drop_rows(inst.cond_tensors, [])) - f0) > 1e-6:
                fails.append("7 empty row-drop changed the score")

    def mean(k):
        return float(np.mean(agg[k])) if agg[k] else float("nan")

    print(f"\n{'=' * 72}\nSIGN ANCHORS (positive = removing it HURT reproduction), n={n}")
    print(f"  f(full) - f(empty text)      = {mean('full'):+.5f}")
    print(f"  f(full) - f(other caption)   = {mean('other'):+.5f}")
    print(f"  best single word (LOO max)   = {mean('loo_max'):+.5f}")
    print(f"  mean LOO, CONTENT words      = {mean('content'):+.5f}  (n={len(agg['content'])})")
    print(f"  mean LOO, FUNCTION words     = {mean('function'):+.5f}  (n={len(agg['function'])})")
    print(f"\nNON-SUBADDITIVITY (diagnostic, not a failure): single-word removal hurt "
          f"MORE\n  than removing the whole caption in "
          f"{100 * np.mean(agg['over_full']):.1f}% of words "
          f"({int(np.sum(agg['over_full']))}/{len(agg['over_full'])}).")
    # 8. content should outrank function words on average
    if not (mean("content") > mean("function")):
        fails.append(f"8 function words score >= content words "
                     f"({mean('function'):.5f} >= {mean('content'):.5f})")

    print(f"\n{'FAILED' if fails else 'ALL CHECKS PASSED'}")
    for f in fails:
        print("  FAIL " + f)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
