"""Pack the token sequences behind Table 5 into the repository.

`generate` writes one `<i>.pt` per caption: every distinct mask's regenerated
sequences under five seeds, the unmasked prompt's, and the seeds-only floor's. They
are EnCodec codes, which barely compress, so a corpus is ~120 MB; it is split into
parts below GitHub's file-size limit. With them a clone can decode the audio and
read it with PaSST, CLAP or any other encoder without generating anything.

    data/paper/tokens/regeneration_<ds>.json           index -> J, k, which sequence each arm uses
    data/paper/tokens/regeneration_<ds>_p<i>of<n>.npz  "<index>/<key>" -> int16 (5, K, T)

    python -m pa_t2a.utils.prepare.tokens --dataset clotho --src work/regeneration_clotho
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from pa_t2a import paths

PART_MB = 45


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--src", required=True, help="generate's output directory")
    ap.add_argument("--out", default="data/paper/tokens")
    args = ap.parse_args()
    src = os.path.join(paths.ROOT, args.src)
    out = os.path.join(paths.ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "*.pt")), key=lambda p: int(os.path.basename(p)[:-3]))
    index, blobs = {}, []
    for f in files:
        b = torch.load(f, map_location="cpu", weights_only=False)
        index[b["index"]] = {"J": b["J"], "k": b["k"], "arm_keys": b["arm_keys"]}
        blobs.append(b)
    raw = sum(v.numel() * 2 for b in blobs for v in b["tokens"].values())
    n = max(1, -(-raw // (PART_MB * 2 ** 20 * 100 // 72)))   # ~72% after compression
    for old in glob.glob(os.path.join(out, f"regeneration_{args.dataset}_p*of*.npz")):
        os.remove(old)
    for p in range(n):
        part = {f"{b['index']}/{k}": v.numpy().astype(np.int16)
                for b in blobs[p::n] for k, v in b["tokens"].items()}
        path = os.path.join(out, f"regeneration_{args.dataset}_p{p}of{n}.npz")
        np.savez_compressed(path, **part)
        print(f"  {os.path.basename(path)}  {os.path.getsize(path) / 1e6:.1f} MB")
    json.dump({str(k): v for k, v in index.items()},
              open(os.path.join(out, f"regeneration_{args.dataset}.json"), "w"))
    print(f"packed {len(index)} captions into {n} parts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
