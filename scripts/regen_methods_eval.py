"""STAGE B -- score each method's picks on the regeneration axis. No likelihood.

For method m, the pre-registered statistic is

    tgt_drop(m) = [drop in the AudioSet class named after m's TOP word,
                   when that word is removed]
                - [same for m's BOTTOM word]

which is the only §1.7 statistic that replicated across two independent samples.
The AudioSet classes come from the word itself, so nothing here touches log p.

Contrasts are computed ONLY on captions where the two methods picked differently
-- where they agree the difference is identically zero and would shrink the CI
for free. The n is reported for every contrast.

    python scripts/regen_methods_eval.py --dir datasets/regen_methods \
        --out results/scores/regen_methods_passt.json        # PaSST environment
"""
import argparse, json, os, sys
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from regen_validate_eval import audioset_labels, match_classes  # noqa: E402
GEN_SR, PASST_SR = 16000, 32000
# Derived from picks.json, never hardcoded: a method added to the comparison
# must not be silently dropped at scoring time. `content` is excluded because its
# top and bottom picks coincide by construction (all candidates are nouns).
def methods_from(picks):
    return [m for m in picks[0]["methods"] if m != "content"]


def boot(v, n=8000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 3: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(v, (n, len(v))), 1)
    return float(np.median(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/regen_methods")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/scores/regen_methods_passt.json")
    args = ap.parse_args()
    import torchaudio
    from hear21passt.base import get_basic_model
    labels = audioset_labels()
    model = get_basic_model(mode="logits").to(args.device).eval()
    d = os.path.join(REPO, args.dir)
    picks = json.load(open(os.path.join(d, "picks.json")))
    METHODS = methods_from(picks)
    print(f"scoring methods: {METHODS}", flush=True)

    @torch.no_grad()
    def probs(wav):
        w = torchaudio.functional.resample(wav.to(args.device), GEN_SR, PASST_SR).squeeze(1)
        return torch.cat([model(w[i:i+15]).softmax(-1) for i in range(0, w.shape[0], 15)]
                         ).float().cpu().numpy()

    rows = []
    for p in picks:
        f = os.path.join(d, f"{p['index']}.pt")
        if not os.path.exists(f): continue
        blob = torch.load(f, map_location="cpu", weights_only=False)
        P = {k: probs(v) for k, v in blob.items() if k != "meta"}
        q0 = P["orig"].mean(0)
        rec = {"index": p["index"], "caption": p["caption"], "methods": {}}
        def drop(word, col):
            idx = match_classes(word, labels)
            if not idx or f"col{col}" not in P: return None
            base = float(q0[idx].sum())
            return base - float(np.mean([q[idx].sum() for q in P[f"col{col}"]]))
        for m in METHODS:
            mm = p["methods"][m]
            dt = drop(mm["top_word"], mm["top_col"])
            db = drop(mm["bot_word"], mm["bot_col"])
            rec["methods"][m] = {"top_word": mm["top_word"], "bot_word": mm["bot_word"],
                                 "top_col": mm["top_col"], "bot_col": mm["bot_col"],
                                 "drop_top": dt, "drop_bot": db,
                                 "tgt_drop": (None if dt is None or db is None else dt - db)}
        rows.append(rec)
        if len(rows) % 25 == 0: print(f"  {len(rows)}", flush=True)

    out = os.path.join(REPO, args.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"))
    print(f"\n{'='*72}\nREGENERATION AXIS  captions={len(rows)}   (no likelihood anywhere)")
    print("\nM1: tgt_drop > 0 per method")
    print(f"  {'method':<10}{'n':>5}{'median':>10}{'  95% CI':>24}{'  판정':>8}")
    for m in METHODS:
        v = [r["methods"][m]["tgt_drop"] for r in rows if r["methods"][m]["tgt_drop"] is not None]
        if len(v) < 3: print(f"  {m:<10}{len(v):>5}   (n too small)"); continue
        med, lo, hi = boot(v)
        print(f"  {m:<10}{len(v):>5}{med:>+10.4f}   [{lo:+.4f}, {hi:+.4f}]{'  PASS' if lo>0 else '  FAIL':>8}")
    print("\nM2-M4: paired, only where the two methods PICKED DIFFERENTLY")
    # contrasts also derived: every method against phi and against chefer, plus
    # the pre-registered chefer-agx. Hardcoding these was how atman/gradcam_a
    # vanished from the first scoring pass.
    CONTRASTS = [("chefer", "agx", "M2 / D2 축"), ("phi", "chefer", "M4")]
    CONTRASTS += [(a, b, "") for a in ("phi", "chefer") for b in METHODS
                  if b not in ("phi", "chefer") and b != "agx"]
    CONTRASTS += [("phi", "agx", "M4")]
    for a, b, tag in CONTRASTS:
        if a not in METHODS or b not in METHODS: continue
        v = [r["methods"][a]["tgt_drop"] - r["methods"][b]["tgt_drop"] for r in rows
             if r["methods"][a]["tgt_drop"] is not None and r["methods"][b]["tgt_drop"] is not None
             and (r["methods"][a]["top_col"] != r["methods"][b]["top_col"]
                  or r["methods"][a]["bot_col"] != r["methods"][b]["bot_col"])]
        if len(v) < 3: print(f"  {a}-{b}: n={len(v)} too small"); continue
        med, lo, hi = boot(v)
        inc = "CI가 0 포함" if lo <= 0 <= hi else ("a>b" if lo > 0 else "b>a")
        print(f"  {a:>7} - {b:<8} n={len(v):>4}  {med:>+8.4f} [{lo:+.4f}, {hi:+.4f}]  {inc:<12} {tag}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
