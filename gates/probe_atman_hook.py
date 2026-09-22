"""Gates for the AtMan hook on the real checkpoint.

The synthetic tests (tests/test_baseline_equivalence.py) prove the OPERATOR
matches the authors' code. They cannot prove it is wired into the right tensor
of the real model. These three do, and each fails loudly rather than silently:

  1. factors == 1  ->  logits equal to no hook at all. NOT bitwise: the
     reference operator subtracts the row min before multiplying, and softmax is
     shift-invariant in exact arithmetic but not in fp32, so 48 layers of that
     shift leave a small residue. 1b separates the two causes -- with the shift
     replaced by identity, factors==1 must be BITWISE identical, which is what
     actually proves the wiring (right tensor, right CFG half, right modules).
  2. monotone      ->  factor 1.0 > 0.5 > 0.1 > 0.0 must give a monotonically
     increasing drop in the objective. Fixes the direction of the operator.
  3. length guard  ->  factors of the wrong J must leave the model untouched,
     so a shape slip degrades to no-op rather than to a wrong number.

    python gates/probe_atman_hook.py
"""
import os, sys, torch, pandas as pd, torch.nn.functional as F
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

@torch.no_grad()
def main() -> int:
    from pa_tta.adapters.audiogen import AudioGenAdapter
    from pa_tta.methods import atman
    d = os.path.join(REPO, "audiogenX", "data", "test")
    caps = pd.read_csv(os.path.join(d, "test.csv"))["caption"].tolist()
    seqs = torch.load(os.path.join(d, "sequences.pt"), map_location="cpu")
    ad = AudioGenAdapter(); ad.lm.eval(); ad.lm.float()

    def logits(inst):
        s2 = torch.cat([inst.seq, inst.seq], 0)
        lg, _ = ad.lm(s2, conditions=[], condition_tensors=inst.cond_tensors, text_mask=None)
        return lg[0].float()

    def obj(inst):
        lp = F.log_softmax(logits(inst), -1); S = lp.shape[1]
        t = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)
        return float(t[inst.valid[:, :S]].mean())

    inst = ad.prepare(caps[0], sequence=seqs[0]); J = int(inst.n_text)
    base_lg = logits(inst); base = obj(inst)
    atman.install_atman_hook()
    fails = []

    atman.set_factors(torch.ones(J))
    d1 = float((logits(inst) - base_lg).abs().max())
    rel = d1 / float(base_lg.abs().max())
    print(f"  1. factors==1 vs no-hook   max|dlogit| = {d1:.3e}  (rel {rel:.2e})")
    if rel > 1e-5: fails.append(f"1 identity rel={rel:.2e}")

    # 1b. same, with the row shift replaced by identity -> isolates fp32 shift
    #     noise from a wiring error. Test-only monkeypatch, never in production.
    orig_op = atman.atman_scores
    atman.atman_scores = lambda s, f: s * f
    d1b = float((logits(inst) - base_lg).abs().max())
    atman.atman_scores = orig_op
    print(f"  1b. no-shift, factors==1   max|dlogit| = {d1b:.3e}")
    if d1b != 0.0: fails.append("1b wiring")

    emb = inst.cond_tensors["description"][0][0]
    drops = []
    for f in (1.0, 0.5, 0.1, 0.0):
        atman.set_factors(atman.suppression_factors(J, 0, embeddings=emb, factor=f,
                                                    conceptual=False))
        drops.append(base - obj(inst))
    print("  2. drop by factor 1.0/0.5/0.1/0.0 = " + "  ".join(f"{x:+.5f}" for x in drops))
    if not all(drops[i] <= drops[i+1] + 1e-9 for i in range(3)): fails.append("2 monotone")

    atman.set_factors(torch.ones(J + 3) * 0.1)
    d3 = float((logits(inst) - base_lg).abs().max())
    print(f"  3. wrong-length factors    max|dlogit| = {d3:.3e}")
    if d3 != 0.0: fails.append("3 length guard")

    atman.set_factors(None)
    print(f"\n{'ALL GATES PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
    return 1 if fails else 0

if __name__ == "__main__":
    raise SystemExit(main())
