"""Pack AudioGenX's explainer masks into one file per corpus.

The explainer writes `<i>.pth` per caption, each carrying the learned mask
together with the factual and counterfactual audio it generated -- several GB per
corpus. Only the mask is read downstream, so this keeps that, in float32 as
written: the mask size k = round(mean(mask) * J) sits on a rounding boundary for
some prompts, and a lower precision would move it.

    python -m pa_t2a.utils.prepare.masks --src audiogenX/results/clotho_fast \
        --n 1045 --out data/paper/masks/clotho.npz
"""
import argparse
import os

import numpy as np
import torch

from pa_t2a import paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the explainer's <ds>_fast directory")
    ap.add_argument("--n", type=int, required=True, help="captions in the corpus")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = os.path.join(paths.ROOT, args.src)
    masks, missing = {}, []
    for i in range(args.n):
        p = os.path.join(src, f"{i}.pth")
        if not os.path.exists(p):
            missing.append(i)
            continue
        m = torch.load(p, map_location="cpu", weights_only=True)["mask"]
        masks[str(i)] = m.float().numpy()
    if missing:
        raise SystemExit(f"{len(missing)} masks missing, e.g. {missing[:5]}: a packed file "
                         f"must cover the whole corpus")
    out = os.path.join(paths.ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **masks)
    print(f"wrote {out}  masks={len(masks)}  {os.path.getsize(out) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
