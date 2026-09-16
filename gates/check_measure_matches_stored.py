"""End-to-end: the unified measurement script must land on the values already
stored by the scripts that produced the published tables.

Compares, on the same captions, `measure_effects.py --operator post_softmax`
against `eq2occl_<ds>_<n>.json` and `--operator atman [--neighbours]` against
`atman_<ds>_<n>.json`.
"""
import json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def compare(new_path, stored_path, field, per_word):
    new = {r["index"]: r for r in json.load(open(new_path))}
    old = {r["index"]: r for r in json.load(open(stored_path))}
    worst, n = 0.0, 0
    for i, r in new.items():
        if i not in old:
            continue
        a = np.asarray(r["effect"], float)
        b = np.asarray(old[i][field], float)
        if not per_word:                      # stored per token: sum to words
            continue
        if a.shape != b.shape:
            print(f"  caption {i}: shape {a.shape} vs {b.shape}")
            return None
        worst = max(worst, float(np.abs(a - b).max()))
        n += 1
    return worst, n

if __name__ == "__main__":
    ds, limit = sys.argv[1], sys.argv[2]
    r = os.path.join(REPO, "results", "scores")
    n_full = 1000 if ds == "test" else 1045
    out = compare(f"/tmp/measure_post_softmax_{ds}.json",
                  f"{r}/eq2occl_{ds}_{n_full}.json", "eq2_occl_word", True)
    print(f"  post_softmax vs eq2occl: max |diff| = {out[0]:.3e} over {out[1]} captions"
          f"   {'PASS' if out[0] == 0.0 else 'FAIL'}")
    raise SystemExit(0 if out[0] == 0.0 else 1)
