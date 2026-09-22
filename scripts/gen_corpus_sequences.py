"""Generate the fixed target sequences Z for a new caption corpus.

Every measurement in this repository scores a FIXED audio-token sequence
that the model itself produced from the unmodified caption -- "prompt attribution
asks which tokens caused THIS output", so the target can never be external audio.
`audiogenX/data/<ds>/sequences.pt` is that target, shape (N, K, S+1) int64, and
`AudioGenAdapter.prepare` slices it into input/target halves.

This builds one for a corpus that has only captions (e.g. Clotho, which ships no
audio we could use anyway -- we need OUR model's output, not Freesound's).

Deterministic per row: seeded by the caption index, so a re-run reproduces the
same corpus and a partial run can be resumed.

    python scripts/gen_corpus_sequences.py --dataset clotho --n 200 --chunk 8
"""

import argparse
import os
import sys
import time

import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="clotho")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=8, help="captions per batch")
    args = ap.parse_args()

    from pa_tta.adapters.audiogen import AudioGenAdapter

    d = os.path.join(REPO, "audiogenX", "data", args.dataset)
    caps = pd.read_csv(os.path.join(d, f"{args.dataset}.csv"))["caption"].tolist()[:args.n]
    out_path = os.path.join(d, "sequences.pt")

    ad = AudioGenAdapter(model_name=args.model)
    ad.lm.eval()

    seqs, t0 = [], time.time()
    for i in range(0, len(caps), args.chunk):
        batch = caps[i:i + args.chunk]
        torch.manual_seed(args.seed0 + i)              # reproducible per chunk
        seq, _, _ = ad.explainer.generate_with_mask(batch)
        seqs.append(seq.cpu())
        if i % (args.chunk * 5) == 0:
            print(f"  [{i}/{len(caps)}] {tuple(seq.shape)}  {time.time() - t0:.0f}s",
                  flush=True)
    S = torch.cat(seqs, 0)
    torch.save(S, out_path)
    print(f"\nwrote {out_path}  shape={tuple(S.shape)}  ({time.time() - t0:.0f}s)")
    print("compare: audiogenX/data/test/sequences.pt is (1000, 4, 254)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
