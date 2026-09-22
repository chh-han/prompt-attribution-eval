"""STAGE A -- regenerate audio with the top-phi vs bottom-phi token removed.

WHAT IT TESTS
-------------
phi was measured in the model's own likelihood on a FIXED sequence
(teacher-forced). This asks the question that
measure cannot: if we delete a high-phi token and let the model GENERATE, does
the audio actually change more than when we delete a low-phi token?

TWO CONTROLS IN THE SELECTION -- without them the answer is already known
-------------------------------------------------------------------------
Naively "highest phi vs lowest phi" compares a long content word against a short
function word, and this repository has already measured both of those priors:

  * length   phi carries a "how many pieces were removed" component; Spearman
             (ntok, phi) stays 0.24-0.35 even inside a POS class.
  * POS      a ONE-BIT content/function predictor reaches rho 0.31-0.40 against
             phi, so a content-vs-function contrast would re-derive that bit
             rather than validate phi.

So both arms remove exactly ONE T5 piece, and both removed words are NOUNS from
the same caption. 123 of the 200 scored captions have >=2 single-piece nouns
with phi>0, and within those the max/min phi ratio has median 7.4x -- the
contrast survives the matching.

ARMS (all share the RNG stream, so the only difference is the mask)
    orig    no intervention
    top     text_mask zeroed on the highest-phi single-piece noun
    bot     text_mask zeroed on the lowest-phi  single-piece noun (phi>0)

The intervention is AudioGenX's Eq.2 (post-softmax zero), which is the closest
generation-time analogue of the arm-B row removal phi was measured with: it
holds the other tokens' vectors fixed and only removes this token's
contribution. It differs in that softmax is NOT renormalised over the
survivors -- stated, not hidden.

    python scripts/regen_validate_gen.py --picks datasets/regen_validate/picks.json \
        --n 50 --seeds 5 --outdir datasets/regen_validate
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--picks", default="datasets/regen_validate/picks.json",
                    help="written by scripts/regen_validate_pick.py (CPU, spaCy)")
    ap.add_argument("--n", type=int, default=50, help="captions")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1234)
    ap.add_argument("--outdir", default="datasets/regen_validate")
    args = ap.parse_args()

    from pa_tta.adapters.audiogen import AudioGenAdapter

    picks = json.load(open(os.path.join(REPO, args.picks)))[:args.n]
    print(f"loaded {len(picks)} picks; phi ratio median "
          f"{np.median([p['phi_ratio'] for p in picks]):.1f}x", flush=True)

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()
    outdir = os.path.join(REPO, args.outdir)
    os.makedirs(outdir, exist_ok=True)

    @torch.no_grad()
    def gen(desc, col, n, J):
        """n samples; col=None means no intervention."""
        m = torch.ones(1, J, device=ad.device)
        if col is not None:
            m[0, col] = 0.0
        seq, _, _ = ad.explainer.generate_with_mask([desc] * n, mask=m)
        return ad.explainer.token_to_audio(seq).cpu()          # (n,1,S) 16 kHz

    t0 = time.time()
    for p in picks:
        path = os.path.join(outdir, f"{p['index']}.pt")
        if os.path.exists(path):
            continue
        blob = {"meta": p}
        for arm, col in (("orig", None), ("top", p["top_col"]), ("bot", p["bot_col"])):
            torch.manual_seed(args.seed0)                      # same stream per arm
            blob[arm] = gen(p["caption"], col, args.seeds, p["J"])
        torch.save(blob, path)
        print(f"  [{p['index']}] {p['top_word']!r}(phi={p['phi_top']:.4f}) vs "
              f"{p['bot_word']!r}({p['phi_bot']:.4f})  {time.time() - t0:.0f}s", flush=True)

    print(f"\nwrote {len(picks)} files to {outdir}  ({time.time() - t0:.0f}s)")
    print("sample rate = AudioGen native 16 kHz; Stage B resamples for PaSST/CLAP.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
