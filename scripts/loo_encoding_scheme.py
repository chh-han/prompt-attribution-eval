"""A vs B: does it matter HOW a word is removed before the T5 encoder?

THE QUESTION (the only measurement needed before the design is fixed)
--------------------------------------------------------------------
To score "what did word w contribute" we need f(text without w). T5 is
BIDIRECTIONAL, so deleting w also moves the vectors of the words that stay:
f(all) - f(all \ w) mixes

    (1) what w contributed through cross-attention, with
    (2) the shift in the OTHER tokens' representations caused by w's absence,

and nothing separates them in principle -- "if that word had not been there" is
genuinely ambiguous in natural language. Two operationalisations answer two
different questions:

    A  TRUE DELETION      drop the word from the string, re-encode with T5.
                          "what if the prompt had never contained it" -- the
                          user-facing question, and what prompt editing does.
                          Measures (1)+(2).
    B  ROW REMOVAL        encode the ORIGINAL string once, then drop w's rows
                          from the cross-attention keys/values.
                          Holds the other tokens' vectors fixed -> (1) alone,
                          and costs ONE T5 encode per prompt instead of L.

So: measure how far apart A and B actually are. If they agree, take B (cheap,
cleaner attribution semantics). If they disagree, the choice is a real one and
has to be argued, not defaulted.

(C, filler substitution, is not run: "is the filler neutral?" is a new unverifiable
assumption, which interval-level verification would have to test separately.)

WHAT IS AND IS NOT CONTROLLED
-----------------------------
* Removal is at WORD level for both arms, so the two vectors are indexed by the
  same units. B drops all T5 pieces of that word; A drops the word from the
  string. EOS is never removed.
* B here is a TRUE key/value removal (the column leaves K and V, so softmax
  renormalises over the survivors). That is NOT AudioGenX's Eq.2 intervention,
  which multiplies POST-softmax weights and therefore shrinks the total
  attention mass instead of renormalising. Three interventions exist; this
  script compares two of them and says so.
* audiocraft adds NO positional embedding to the cross-attention source
  (`cross_attention_pos_emb=False`, asserted at runtime), and the fuser drops
  the condition mask entirely -- padding is carried as zero rows. So A's length
  change cannot shift a decoder-side position code; whatever (2) it produces
  comes from T5's own encoder.
* f = out_norm(transformer(...)), the conditional latent AudioGenX optimises
  against, teacher-forced on the caption's own stored sequence. Effect size is
  mean_t (1 - cos) over steps, delay-pattern positions dropped.

    python scripts/loo_encoding_scheme.py --dataset test --limit 200 \
        --out results/scores/loo_scheme_test_200.json
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

HEAD_SPECIAL, TAIL_SPECIAL = 4, 2      # delay-pattern positions, dropped from aggregates


def spearman(x, y) -> float:
    """Rank correlation with average ties. No scipy in venv-audiogenx."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[order] = np.arange(1, len(v) + 1)
        s = v[order]
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + 1 + j + 1) / 2
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def word_spans(caption, tok):
    """[(word, [token indices]), ...] for the caption's own T5 encoding.

    Uses offset mapping so a word's pieces are found by character range; the
    piece count is what B removes and the string minus that character range is
    what A re-encodes.
    """
    enc = tok(caption, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    words, start = [], 0
    for m in list(__import__("re").finditer(r"\S+", caption)):
        words.append((m.group(0), m.start(), m.end()))
    out = []
    for w, s, e in words:
        idx = [i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
        if idx:
            out.append((w, s, e, idx))
    return out, len(offs)


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pa_tta.adapters.audiogen import AudioGenAdapter, _detach_conditions

    data_dir = os.path.join(REPO, "audiogenX", "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    ad.lm.float()
    dev = ad.device
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")

    fuser = ad.lm.fuser
    assert not getattr(fuser, "cross_attention_pos_emb", False), (
        "cross_attention_pos_emb is ON: the text side would carry a position code, "
        "so arm A's length change would confound with the encoding change")

    out_norm = ad.lm.out_norm
    ln_out = {}
    h = out_norm.register_forward_hook(lambda _m, _a, o: ln_out.__setitem__("o", o.detach()))

    def encode(text):
        """Conditional-only condition tensors for one string."""
        attributes, _ = ad.explainer.prepare_tokens_and_attributes([text])
        tokenized = ad.lm.condition_provider.tokenize(attributes)
        return _detach_conditions(ad.lm.condition_provider(tokenized))

    def latent(cond, seq):
        ln_out.clear()
        ad.lm(seq, conditions=[], condition_tensors=cond, text_mask=None)
        return ln_out["o"][0].float()                      # (S, D), conditional only

    def drop_rows(cond, idx):
        """TRUE key/value removal: the columns leave the cross-attention source."""
        out = {}
        for k, (emb, mask) in cond.items():
            keep = [i for i in range(emb.shape[1]) if i not in set(idx)]
            out[k] = (emb[:, keep], mask[:, keep])
        return out

    rows, t_prev = [], __import__("time").time()
    n = min(args.limit, len(captions))
    for ci in range(n):
        caption = captions[ci]
        seq = sequences[ci].unsqueeze(0)[:, :, :-1].to(dev)      # same slice as prepare()
        spans, n_tok = word_spans(caption, tok)
        cond0 = encode(caption)
        J = cond0["description"][0].shape[1]
        if J != n_tok:
            print(f"  [{ci}] SKIP: conditioner J={J} != tokenizer {n_tok}", flush=True)
            continue

        E0 = latent(cond0, seq)
        S = E0.shape[0]
        keep = torch.ones(S, dtype=torch.bool)
        keep[:HEAD_SPECIAL] = False
        keep[S - TAIL_SPECIAL:] = False

        def effect(E):
            c = torch.nn.functional.cosine_similarity(E0, E, dim=-1)
            return float((1 - c)[keep].mean())

        dA, dB, words = [], [], []
        for w, s, e, idx in spans:
            # A: delete the characters, re-encode the survivor string
            txt = (caption[:s] + caption[e:]).replace("  ", " ").strip()
            if not txt:
                continue
            dA.append(effect(latent(encode(txt), seq)))
            # B: same word, but only its rows leave the encoded K/V
            dB.append(effect(latent(drop_rows(cond0, idx), seq)))
            words.append(w)

        if len(words) < 3:
            continue
        rho = spearman(dA, dB)
        rows.append({
            "index": ci, "caption": caption, "n_words": len(words), "J": int(J),
            "spearman": rho,
            "top1_same": bool(int(np.argmax(dA)) == int(np.argmax(dB))),
            "mean_A": float(np.mean(dA)), "mean_B": float(np.mean(dB)),
            "words": words, "dA": dA, "dB": dB,
        })
        if ci < 3 or ci % 25 == 0:
            now = __import__("time").time()
            print(f"  [{ci}] {now - t_prev:5.1f}s  L={len(words)}  rho={rho:+.3f}  "
                  f"A={np.mean(dA):.4f}  B={np.mean(dB):.4f}", flush=True)
            t_prev = now
        if args.out and len(rows) % 25 == 0:
            json.dump(rows, open(args.out, "w"))

    h.remove()
    if not rows:
        print("no rows")
        return 1

    rho = np.array([r["spearman"] for r in rows])
    rho = rho[~np.isnan(rho)]
    ratio = np.array([r["mean_A"] / r["mean_B"] for r in rows if r["mean_B"] > 0])
    print(f"\n{'=' * 76}\nA (re-encode) vs B (row removal)   prompts={len(rows)}")
    print(f"  Spearman per prompt: median={np.median(rho):+.4f}  mean={rho.mean():+.4f}"
          f"  [p25 {np.percentile(rho, 25):+.3f}, p75 {np.percentile(rho, 75):+.3f}]")
    print(f"    rho > 0.9: {100 * (rho > 0.9).mean():.0f}%   > 0.7: {100 * (rho > 0.7).mean():.0f}%"
          f"   < 0.3: {100 * (rho < 0.3).mean():.0f}%   < 0: {100 * (rho < 0).mean():.0f}%")
    print(f"  top-1 word agrees: {100 * np.mean([r['top1_same'] for r in rows]):.0f}%")
    print(f"  effect size A/B ratio: median={np.median(ratio):.3f} "
          f"(A mean={np.mean([r['mean_A'] for r in rows]):.4f}, "
          f"B mean={np.mean([r['mean_B'] for r in rows]):.4f})")
    print("\nB is TRUE key/value removal, NOT AudioGenX's post-softmax Eq.2 multiply.")

    if args.out:
        json.dump(rows, open(args.out, "w"))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
