"""STAGE A-0 (CPU) -- choose the two nouns to delete, before any GPU time.

Selection needs spaCy, which lives in venv-tag; generation needs audiocraft,
which lives in venv-audiogenx (aarch64). Keeping them in one script would put a
spaCy import inside the GPU job. Splitting also means the picks can be READ
before an hour of generation is spent on them.

Selection rule and why both controls are needed: see regen_validate_gen.py.

    env/venv-tag/bin/python scripts/regen_validate_pick.py --n 50
"""

import argparse
import json
import os
import re

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="ctxpairs_test_200_fp32.json")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--skip", type=int, default=0,
                    help="skip the first SKIP qualifying captions -> an "
                         "INDEPENDENT sample disjoint from an earlier run")
    ap.add_argument("--out", default="datasets/regen_validate/picks.json")
    args = ap.parse_args()

    import spacy
    from transformers import AutoTokenizer

    rows = json.load(open(f"{REPO}/results/scores/{args.pairs}"))
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")
    nlp = spacy.load("en_core_web_sm")

    picks = []
    for r in rows:
        cap = r["caption"]
        doc = nlp(cap)
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap)]
        enc = tok(cap, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        cols = [[i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
                for s, e in spans]
        pos = []
        for s, e in spans:
            h = [t.pos_ for t in doc if t.idx < e and t.idx + len(t.text) > s]
            pos.append(h[0] if h else "X")
        d = np.asarray(r["d1"], float)
        cand = [i for i in range(len(spans))
                if len(cols[i]) == 1 and d[i] > 0 and pos[i] == "NOUN"]
        if len(cand) < 2:
            continue
        hi = max(cand, key=lambda i: d[i])
        lo = min(cand, key=lambda i: d[i])
        picks.append({"index": r["index"], "caption": cap, "J": len(offs),
                      "top_word": cap[spans[hi][0]:spans[hi][1]], "top_col": cols[hi][0],
                      "bot_word": cap[spans[lo][0]:spans[lo][1]], "bot_col": cols[lo][0],
                      "phi_top": float(d[hi]), "phi_bot": float(d[lo]),
                      "phi_ratio": float(d[hi] / max(d[lo], 1e-9))})
        if len(picks) >= args.n + args.skip:
            break
    picks = picks[args.skip:]

    ratios = np.array([p["phi_ratio"] for p in picks])
    print(f"selected {len(picks)} captions")
    print(f"  phi_top median = {np.median([p['phi_top'] for p in picks]):.5f}")
    print(f"  phi_bot median = {np.median([p['phi_bot'] for p in picks]):.5f}")
    print(f"  ratio median   = {np.median(ratios):.1f}x   "
          f"p25 = {np.percentile(ratios, 25):.1f}x   min = {ratios.min():.1f}x")
    print(f"\n  {'idx':>5}  {'top (phi)':<28}{'bottom (phi)':<28}caption")
    for p in picks[:15]:
        print(f"  {p['index']:>5}  {p['top_word']:<12}{p['phi_top']:>8.4f}    "
              f"{p['bot_word']:<12}{p['phi_bot']:>8.4f}    {p['caption'][:44]}")
    path = os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(picks, open(path, "w"))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
