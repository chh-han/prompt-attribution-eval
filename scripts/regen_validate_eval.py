"""STAGE B -- did deleting the high-phi noun change the audio more than the low-phi one?

Reads the waveforms Stage A wrote and classifies every clip with frozen PaSST
(`get_basic_model(mode="logits")`, the same path `eval_passt_metrics.py` uses).
AudioCaps is derived from AudioSet, so PaSST's 527 classes are the native label
space for these captions -- and because the classes are NAMED, the removed word
can be looked up directly, which is the targeted test a generic distance cannot do.

FOUR NUMBERS PER CAPTION
------------------------
    fid(arm)     drop in the ORIGINAL's top-1 class probability
    kl(arm)      KL(arm || orig), the convention in eval/metrics.py
    tgt(w, arm)  drop in the probability of the AudioSet class matching word w
    floor        the same statistics computed orig-vs-orig, leave-one-seed-out

THE FLOOR IS NOT OPTIONAL. The model samples with top_k=250, so two seeds of the
SAME prompt already differ: in raw waveform terms the seed-to-seed distance
(0.62) exceeded the effect of deleting the low-phi word (0.53) in the first
file. Any arm effect has to be read against that.

SPECIFICITY (the 2x2 that makes this more than "something changed")
-------------------------------------------------------------------
    tgt(top_word, arm=top)  should drop
    tgt(top_word, arm=bot)  should not
    tgt(bot_word, arm=bot)  should drop (weakly)
    tgt(bot_word, arm=top)  should not
A generic "the audio moved" result is compatible with the intervention just
adding noise; the off-diagonal staying put is what rules that out.

    python scripts/regen_validate_eval.py --dir datasets/regen_validate \
        --out results/scores/regen_validate_passt.json      # PaSST environment
"""

import argparse
import json
import os
import re
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

GEN_SR, PASST_SR = 16000, 32000


def audioset_labels():
    """527 AudioSet class names, in PaSST's output order."""
    import csv
    import urllib.request
    cache = os.path.join(REPO, "datasets", "artifacts", "audioset_labels.csv")
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        url = ("https://raw.githubusercontent.com/qiuqiangkong/"
               "audioset_tagging_cnn/master/metadata/class_labels_indices.csv")
        urllib.request.urlretrieve(url, cache)
    with open(cache) as f:
        rows = list(csv.DictReader(f))
    return [r["display_name"] for r in sorted(rows, key=lambda r: int(r["index"]))]


def match_classes(word, labels):
    """AudioSet classes whose name contains `word` as a whole word."""
    w = re.escape(word.lower().strip(".,;:'\"").rstrip("s"))
    pat = re.compile(rf"\b{w}s?\b")
    return [i for i, name in enumerate(labels) if pat.search(name.lower())]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/regen_validate")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--out", default="results/scores/regen_validate_passt.json")
    args = ap.parse_args()

    import torchaudio                     # venv-passt has torchaudio, not julius
    from hear21passt.base import get_basic_model

    labels = audioset_labels()
    model = get_basic_model(mode="logits").to(args.device).eval()
    d = os.path.join(REPO, args.dir)
    picks = json.load(open(os.path.join(d, "picks.json")))

    @torch.no_grad()
    def probs(wav):                                   # (n,1,S) 16 kHz -> (n,527)
        w = torchaudio.functional.resample(wav.to(args.device), GEN_SR, PASST_SR).squeeze(1)
        out = []
        for i in range(0, w.shape[0], args.batch):
            out.append(model(w[i:i + args.batch]).softmax(-1))
        return torch.cat(out).float().cpu().numpy()

    def kl(p, q):                                     # KL(p || q), q = reference
        p = np.clip(p, 1e-12, None)
        q = np.clip(q, 1e-12, None)
        return float((p * (np.log(p) - np.log(q))).sum())

    rows = []
    for p in picks:
        path = os.path.join(d, f"{p['index']}.pt")
        if not os.path.exists(path):
            continue
        blob = torch.load(path, map_location="cpu", weights_only=False)
        P = {arm: probs(blob[arm]) for arm in ("orig", "top", "bot")}
        q0 = P["orig"].mean(0)
        y = int(q0.argmax())

        rec = {"index": p["index"], "caption": p["caption"], "top1_class": labels[y],
               "top_word": p["top_word"], "bot_word": p["bot_word"],
               "phi_top": p["phi_top"], "phi_bot": p["phi_bot"],
               "phi_ratio": p["phi_ratio"]}

        # leave-one-seed-out floor: each orig seed against the mean of the others
        n = P["orig"].shape[0]
        fl_fid, fl_kl = [], []
        for i in range(n):
            ref = np.delete(P["orig"], i, axis=0).mean(0)
            yy = int(ref.argmax())
            fl_fid.append(float(ref[yy] - P["orig"][i][yy]))
            fl_kl.append(kl(P["orig"][i], ref))
        rec["floor_fid"] = float(np.mean(fl_fid))
        rec["floor_kl"] = float(np.mean(fl_kl))

        for arm in ("top", "bot"):
            rec[f"fid_{arm}"] = float(np.mean([q0[y] - q[y] for q in P[arm]]))
            rec[f"kl_{arm}"] = float(np.mean([kl(q, q0) for q in P[arm]]))

        # targeted: the AudioSet classes named after each removed word
        for tag, word in (("tw", p["top_word"]), ("bw", p["bot_word"])):
            idx = match_classes(word, labels)
            rec[f"{tag}_classes"] = [labels[i] for i in idx]
            if not idx:
                continue
            base = float(q0[idx].sum())
            rec[f"{tag}_base"] = base
            for arm in ("top", "bot"):
                v = float(np.mean([q[idx].sum() for q in P[arm]]))
                rec[f"{tag}_drop_{arm}"] = base - v
            rec[f"{tag}_floor"] = float(np.mean(
                [np.delete(P["orig"], i, 0).mean(0)[idx].sum() - P["orig"][i][idx].sum()
                 for i in range(n)]))
        rows.append(rec)
        if len(rows) % 10 == 0:
            print(f"  {len(rows)}/{len(picks)}", flush=True)

    out = os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"))

    def boot(v, n=4000, seed=0):
        v = np.asarray(v, float)
        rng = np.random.default_rng(seed)
        m = np.median(rng.choice(v, (n, len(v))), 1)
        return np.median(v), np.percentile(m, 2.5), np.percentile(m, 97.5)

    print(f"\n{'=' * 74}\nREGENERATION CHECK   captions={len(rows)}")
    print(f"  {'quantity':<26}{'median':>10}{'  95% CI':>24}")
    for k in ("floor_fid", "fid_bot", "fid_top", "floor_kl", "kl_bot", "kl_top"):
        m, lo, hi = boot([r[k] for r in rows])
        print(f"  {k:<26}{m:>+10.4f}   [{lo:+.4f}, {hi:+.4f}]")
    for k in ("fid", "kl"):
        m, lo, hi = boot([r[f"{k}_top"] - r[f"{k}_bot"] for r in rows])
        star = "  <-- CI excludes 0" if (lo > 0 or hi < 0) else ""
        print(f"  {k + '_top - ' + k + '_bot':<26}{m:>+10.4f}   [{lo:+.4f}, {hi:+.4f}]{star}")

    print("\n  SPECIFICITY (drop in the class named after the word; n = captions matched)")
    print(f"  {'':<22}{'arm=top':>12}{'arm=bot':>12}{'floor':>12}{'n':>5}")
    for tag, nm in (("tw", "top word's class"), ("bw", "bot word's class")):
        sub = [r for r in rows if f"{tag}_drop_top" in r]
        if not sub:
            continue
        print(f"  {nm:<22}{np.median([r[f'{tag}_drop_top'] for r in sub]):>+12.4f}"
              f"{np.median([r[f'{tag}_drop_bot'] for r in sub]):>+12.4f}"
              f"{np.median([r[f'{tag}_floor'] for r in sub]):>+12.4f}{len(sub):>5}")

    rho = np.corrcoef([np.log(r["phi_ratio"]) for r in rows],
                      [r["fid_top"] - r["fid_bot"] for r in rows])[0, 1]
    print(f"\n  corr(log phi ratio, fid_top - fid_bot) = {rho:+.3f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
