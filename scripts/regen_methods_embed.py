"""How far did the GENERATED AUDIO move -- embedding distance, not a target class.

This is the AudioGenX-style question ("regenerate and measure the change") rather
than the targeted class test of `regen_methods_eval.py`. Same audio, no
regeneration: `datasets/regen_methods/*.pt` already holds original + one arm per
distinct removal, 5 seeds each, all arms sharing the RNG stream.

    d(arm)  = 1 - cos( mean PaSST embedding of orig , mean of arm )
    fid(arm)= drop in the ORIGINAL's top-1 AudioSet class probability   [AudioGenX]
    kl(arm) = KL(arm || orig) over the 527 classes                      [AudioGenX]
    floor   = the same, orig-vs-orig, leave-one-seed-out

    moved(m) = d(m's top word removed) - d(m's bottom word removed)

★ NOT PRE-REGISTERED. The preregistration fixed the targeted-class
statistic before the run; this is a different statistic on the same audio, so it
is EXPLORATORY and its job is to generate the next hypothesis, not to settle one.

    python scripts/regen_methods_embed.py --dir datasets/regen_methods \
        --out results/scores/regen_methods_embed.json        # PaSST environment
"""
import argparse, json, os, sys
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
GEN_SR, PASST_SR = 16000, 32000
# Derived from picks.json, never hardcoded: a method added to the comparison
# must not be silently dropped at scoring time. `content` is excluded because its
# top and bottom picks coincide by construction (all candidates are nouns).
def methods_from(picks):
    return [m for m in picks[0]["methods"] if m != "content"]


def boot(v, n=8000, seed=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 3: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(v, (n, len(v))), 1)
    return float(np.median(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/regen_methods")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/scores/regen_methods_embed.json")
    args = ap.parse_args()
    import torchaudio
    from hear21passt.base import get_basic_model
    model = get_basic_model(mode="all").to(args.device).eval()   # logits + features
    d = os.path.join(REPO, args.dir)
    picks = json.load(open(os.path.join(d, "picks.json")))
    METHODS = methods_from(picks)
    print(f"scoring methods: {METHODS}", flush=True)

    @torch.no_grad()
    def encode(wav):
        w = torchaudio.functional.resample(wav.to(args.device), GEN_SR, PASST_SR).squeeze(1)
        out = torch.cat([model(w[i:i+15]) for i in range(0, w.shape[0], 15)]).float()
        return out[:, :527].softmax(-1).cpu().numpy(), out[:, 527:].cpu().numpy()

    def cosd(a, b):
        a, b = a / (np.linalg.norm(a) + 1e-12), b / (np.linalg.norm(b) + 1e-12)
        return float(1 - a @ b)

    def kl(p, q):
        p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
        return float((p * (np.log(p) - np.log(q))).sum())

    rows = []
    for p in picks:
        f = os.path.join(d, f"{p['index']}.pt")
        if not os.path.exists(f): continue
        blob = torch.load(f, map_location="cpu", weights_only=False)
        P, E = {}, {}
        for k, v in blob.items():
            if k == "meta": continue
            P[k], E[k] = encode(v)
        e0, q0 = E["orig"].mean(0), P["orig"].mean(0)
        y = int(q0.argmax())
        n = E["orig"].shape[0]
        rec = {"index": p["index"], "caption": p["caption"],
               "floor_d": float(np.mean([cosd(np.delete(E["orig"], i, 0).mean(0), E["orig"][i])
                                         for i in range(n)])),
               "floor_kl": float(np.mean([kl(P["orig"][i], np.delete(P["orig"], i, 0).mean(0))
                                          for i in range(n)])),
               "methods": {}}
        def arm(col):
            k = f"col{col}"
            if k not in E: return None
            return {"d": cosd(e0, E[k].mean(0)),
                    "fid": float(np.mean([q0[y] - q[y] for q in P[k]])),
                    "kl": float(np.mean([kl(q, q0) for q in P[k]]))}
        for m in METHODS:
            mm = p["methods"][m]
            a, b = arm(mm["top_col"]), arm(mm["bot_col"])
            rec["methods"][m] = {"top_col": mm["top_col"], "bot_col": mm["bot_col"],
                                 "top": a, "bot": b}
        rows.append(rec)
        if len(rows) % 25 == 0: print(f"  {len(rows)}", flush=True)

    out = os.path.join(REPO, args.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"))
    print(f"\n{'='*74}\nEMBEDDING MOVEMENT  captions={len(rows)}   [EXPLORATORY -- not pre-registered]")
    fd, fk = boot([r["floor_d"] for r in rows]), boot([r["floor_kl"] for r in rows])
    print(f"  seed floor: 1-cos = {fd[0]:.4f} [{fd[1]:.4f},{fd[2]:.4f}]   "
          f"KL = {fk[0]:.4f} [{fk[1]:.4f},{fk[2]:.4f}]")
    for stat in ("d", "fid", "kl"):
        print(f"\n  --- {stat} ---")
        print(f"  {'method':<9}{'top':>10}{'bot':>10}{'top-bot':>10}{'  95% CI':>22}{'n':>5}")
        for m in METHODS:
            t = [r["methods"][m]["top"][stat] for r in rows if r["methods"][m]["top"]]
            b = [r["methods"][m]["bot"][stat] for r in rows if r["methods"][m]["bot"]]
            v = [r["methods"][m]["top"][stat] - r["methods"][m]["bot"][stat] for r in rows
                 if r["methods"][m]["top"] and r["methods"][m]["bot"]]
            md, lo, hi = boot(v)
            print(f"  {m:<9}{np.median(t):>10.4f}{np.median(b):>10.4f}{md:>+10.4f}"
                  f"   [{lo:+.4f},{hi:+.4f}]{len(v):>5}")
        print(f"  paired between methods (only where picks differ):")
        pairs2 = [("chefer", "agx"), ("phi", "chefer"), ("phi", "agx")]
        pairs2 += [(a, b) for a in ("phi", "chefer") for b in METHODS
                   if b not in ("phi", "chefer", "agx")]
        for a2, b2 in pairs2:
            if a2 not in METHODS or b2 not in METHODS: continue
            v = [r["methods"][a2]["top"][stat] - r["methods"][a2]["bot"][stat]
                 - (r["methods"][b2]["top"][stat] - r["methods"][b2]["bot"][stat])
                 for r in rows
                 if all(r["methods"][x][y] for x in (a2, b2) for y in ("top", "bot"))
                 and (r["methods"][a2]["top_col"] != r["methods"][b2]["top_col"]
                      or r["methods"][a2]["bot_col"] != r["methods"][b2]["bot_col"])]
            md, lo, hi = boot(v)
            tag = "CI 0 포함" if lo <= 0 <= hi else ("a>b" if lo > 0 else "b>a")
            print(f"    {a2:>7} - {b2:<8} n={len(v):>4} {md:>+8.4f} [{lo:+.4f},{hi:+.4f}]  {tag}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
