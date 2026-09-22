"""ContextCite's objective on AudioGen: exact leave-one-out over prompt words.

THE PORT (SelfCite appendix B.1's statement of ContextCite, arXiv 2502.09604)
----------------------------------------------------------------------------
ContextCite scores a context element by how the model's probability of its own
response moves when that element is ablated:

    f(v) := p_LM(R | ABLATE(C, v), Q),     g(v) := sigma^-1(f(v))

Mapped to text-to-audio: R -> the audio token sequence Z, C -> the prompt tokens,
Q -> nothing. **The logit transform is dropped**: p(Z) over ~1000 audio tokens is
astronomically small, sigma^-1 of it is meaningless, so we work in log p directly.

    f(v) = log p(Z | U_v) = sum_t log p(z_t | z_<t, U_v)

Reported per token (`exp(mean log p)`-style nats) rather than summed --
JOPA_AUDIT 3: a length-sum lets thousands of audio tokens swallow the text
signal. For LOO this is only a rescaling by 1/N_valid and cannot change any
ranking, but it keeps the numbers on the same scale as everything else here.

The rest of ContextCite -- Bernoulli(p) sampling of v, one forward per ablation,
LASSO on the (v, f(v)) pairs -- is unnecessary at this size: with L <= 16 words
the LOO set is exhaustive, so the scores below are EXACT, not surrogate fits.

TWO ABLATION SEMANTICS, BOTH RUN
--------------------------------
`ABLATE` is underdetermined for a bidirectional encoder (scripts/loo_encoding_scheme.py):

    A  delete the word from the string and re-encode with T5   (ContextCite's own
       reading; measures the direct contribution PLUS the shift it causes in the
       other tokens' representations)
    B  encode once, drop that word's rows from the cross-attention K/V
       (holds the others fixed; the direct part alone)

Measured on the latent objective, A inflates FUNCTION words 7.2x relative to B
and picks `as`/`and` as the top word in 39/198 prompts. So the scheme is not a
detail, and both arms are computed here from the same forwards.

BYPRODUCT: THE PER-STEP PROFILE
-------------------------------
The same forward gives log p at every audio step, so

    profile[j, t] = log p(z_t | full) - log p(z_t | without word j)

falls out at no extra cost. That is a per-step, per-word attribution in the
model's own likelihood -- the quantity AudioGenX's per-step mask claims to
represent, and it is stored so the comparison can be made on CPU afterwards.

    python scripts/contextcite_loo.py --dataset test --limit 200 \
        --out results/scores/ctxcite_test_200.json \
        --profiles results/scores/ctxcite_test_200_profiles.npz
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


def word_spans(caption, tok):
    """[(word, char_start, char_end, [token indices])] for the caption's T5 encoding."""
    enc = tok(caption, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    out = []
    for m in re.finditer(r"\S+", caption):
        s, e = m.start(), m.end()
        idx = [i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
        if idx:
            out.append((m.group(0), s, e, idx))
    return out, len(offs)


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--out", default=None)
    ap.add_argument("--profiles", default=None,
                    help="npz for the per-step profiles (float16)")
    args = ap.parse_args()
    arms = args.arms.split(",")

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")

    def step_logprobs(inst, cond):
        """Per-(codebook, step) log p of the FIXED sequence under `cond`.

        Same semantics as AudioGenAdapter.reproduction_logprobs: CFG-combined
        logits, because that is the distribution the sequence was sampled from.
        """
        seq2 = torch.cat([inst.seq, inst.seq], dim=0)
        with ad.explainer.autocast:
            all_lg, _ = ad.lm(seq2, conditions=[], condition_tensors=cond, text_mask=None)
        c, u = all_lg.split(1, dim=0)
        lp = F.log_softmax((u + (c - u) * ad.cfg)[0].float(), dim=-1)
        S = lp.shape[1]
        tgt = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)      # (K,S)
        v = inst.valid[:, :S]
        per_step = (tgt * v).sum(0) / v.sum(0).clamp_min(1)                # (S,)
        return float(tgt[v].mean()), per_step.cpu()

    def drop_rows(cond, idx):
        s = set(idx)
        return {k: (e[:, [i for i in range(e.shape[1]) if i not in s]],
                    m[:, [i for i in range(m.shape[1]) if i not in s]])
                for k, (e, m) in cond.items()}

    rows, profiles, t_prev = [], {}, time.time()
    n = min(args.limit, len(captions))
    for ci in range(n):
        caption = captions[ci]
        inst = ad.prepare(caption, sequence=sequences[ci])
        spans, n_tok = word_spans(caption, tok)
        J = inst.cond_tensors["description"][0].shape[1]
        if J != n_tok:
            print(f"  [{ci}] SKIP tokenizer mismatch J={J} vs {n_tok}", flush=True)
            continue

        f0, p0 = step_logprobs(inst, inst.cond_tensors)
        rec = {"index": ci, "caption": caption, "J": int(J), "f_full": f0,
               "words": [w for w, _, _, _ in spans]}
        for arm in arms:
            d, prof = [], []
            for w, s, e, idx in spans:
                if arm == "B":
                    cond = drop_rows(inst.cond_tensors, idx)
                    inst_a = inst
                else:
                    txt = re.sub(r"\s+", " ", caption[:s] + caption[e:]).strip()
                    if not txt:
                        d.append(float("nan"))
                        prof.append(np.zeros_like(p0.numpy()))
                        continue
                    # re-encode: prepare() rebuilds the cond+null pair at the new
                    # length, so the CFG halves stay shape-consistent
                    inst_a = ad.prepare(txt, sequence=sequences[ci])
                    cond = inst_a.cond_tensors
                f, p = step_logprobs(inst_a, cond)
                d.append(f0 - f)                      # >0: removing the word HURT
                prof.append((p0 - p).numpy())
            rec[f"dlogp_{arm}"] = d
            profiles[f"{ci}_{arm}"] = np.asarray(prof, dtype=np.float16)
        rows.append(rec)

        if ci < 3 or ci % 25 == 0:
            now = time.time()
            best = rec["words"][int(np.nanargmax(rec[f"dlogp_{arms[-1]}"]))]
            print(f"  [{ci}] {now - t_prev:5.1f}s  L={len(spans)}  f_full={f0:.4f}  "
                  f"top({arms[-1]})={best!r}", flush=True)
            t_prev = now
        if args.out and len(rows) % 25 == 0:
            json.dump(rows, open(args.out, "w"))

    if not rows:
        print("no rows")
        return 1

    print(f"\n{'=' * 76}\nContextCite LOO on AudioGen   prompts={len(rows)}  arms={arms}")
    print(f"  f(full) per-token log p: mean={np.mean([r['f_full'] for r in rows]):.4f} nats")
    for arm in arms:
        allv = np.concatenate([np.asarray(r[f"dlogp_{arm}"], float) for r in rows])
        allv = allv[~np.isnan(allv)]
        print(f"  arm {arm}: LOO drop  mean={allv.mean():+.5f}  median={np.median(allv):+.5f}"
              f"  max={allv.max():+.5f}  negative(removal HELPS)={100 * (allv < 0).mean():.0f}%")
    if len(arms) == 2:
        from statistics import median

        def rank(v):
            v = np.asarray(v, float)
            o = np.argsort(-v)
            r = np.empty(len(v))
            r[o] = np.arange(len(v))
            return r
        rhos, same = [], []
        for r in rows:
            a, b = np.asarray(r["dlogp_A"], float), np.asarray(r["dlogp_B"], float)
            ok = ~(np.isnan(a) | np.isnan(b))
            if ok.sum() < 3:
                continue
            ra, rb = rank(a[ok]), rank(b[ok])
            if ra.std() and rb.std():
                rhos.append(float(np.corrcoef(ra, rb)[0, 1]))
                same.append(int(np.argmax(a[ok])) == int(np.argmax(b[ok])))
        print(f"  A vs B on THIS objective: Spearman median={median(rhos):+.4f}, "
              f"top-1 agrees {100 * np.mean(same):.0f}%  (n={len(rhos)})")

    if args.out:
        json.dump(rows, open(args.out, "w"))
        print(f"wrote {args.out}")
    if args.profiles:
        np.savez_compressed(args.profiles, **profiles)
        print(f"wrote {args.profiles}  ({len(profiles)} matrices)")
    print("\nEXACT LOO (no LASSO, no sampling). Ablation semantics: see the docstring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
