"""Build `conds.pt`, the latent AudioGenX's explainer optimises against, from the
stored target sequences.

AudioGenX's own `gen_audio.py` writes sequences.pt and conds.pt together, so
running it on a corpus that already has its targets would draw new sequences and
invalidate every score measured on the old ones. This reproduces conds from the
stored sequences through the explainer's own reproduce path instead. `--verify`
recomputes them for a corpus that already has a conds.pt and compares.

    python -m pa_t2a.exp.attribution.build_conds --dataset clotho
"""
import argparse
import os
import time

import pandas as pd
import torch

from pa_t2a import paths


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="clotho")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    from pa_t2a.adapters.audiogen import AudioGenAdapter
    d = os.path.join(paths.AUDIOGENX, "data", args.dataset)
    caps = pd.read_csv(os.path.join(d, f"{args.dataset}.csv"))["caption"].tolist()
    seqs = torch.load(os.path.join(d, "sequences.pt"), map_location="cpu")
    n = seqs.shape[0] if not args.limit else min(args.limit, seqs.shape[0])
    ad = AudioGenAdapter()
    ad.lm.eval()
    out, t0 = [], time.time()
    for i in range(0, n, args.batch):
        b = min(args.batch, n - i)
        seq = seqs[i:i + b].to(ad.device)
        _, _, outs = ad.explainer.generate_with_mask(
            caps[i:i + b], is_reproduce=True, gen_sequence=seq)
        cond, _ = outs.detach().cpu().split(outs.shape[0] // 2, dim=0)
        out.append(cond)
        if i % (args.batch * 20) == 0:
            print(f"  [{i}/{n}] {time.time() - t0:.0f}s", flush=True)
    C = torch.cat(out, 0)
    print(f"built conds {tuple(C.shape)}")
    if args.verify:
        ref = torch.load(os.path.join(d, "conds.pt"), map_location="cpu")[:n]
        rel = float((C - ref).abs().max() / ref.abs().max())
        print(f"  vs stored conds.pt: rel max|diff| = {rel:.3e}  "
              f"{'REPRODUCE PATH FAITHFUL' if rel < 1e-4 else 'MISMATCH -- do not use'}")
        return 0 if rel < 1e-4 else 1
    torch.save(C, os.path.join(d, "conds.pt"))
    print(f"wrote {d}/conds.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
