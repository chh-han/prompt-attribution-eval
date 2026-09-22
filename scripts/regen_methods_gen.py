"""STAGE A -- regenerate with each method's chosen word removed.

Shared pool: methods agree on the top word 43-47% of the time, so the DISTINCT
removals are generated once and every method reads the arms it needs. Arms share
the RNG stream, so a difference is the mask and nothing else. The intervention is
the same `text_mask` Eq.2 knob §1.7 used.

Resumable: a caption whose .pt exists is skipped.

    python scripts/regen_methods_gen.py --seeds 5 \
        --picks datasets/regen_methods/picks.json --outdir datasets/regen_methods
"""
import argparse, json, os, sys, time
import torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", default="datasets/regen_methods/picks.json")
    ap.add_argument("--outdir", default="datasets/regen_methods")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1234)
    ap.add_argument("--chunk", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
    ap.add_argument("--nchunks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    args = ap.parse_args()
    from pa_tta.adapters.audiogen import AudioGenAdapter
    picks = json.load(open(os.path.join(REPO, args.picks)))
    if args.chunk >= 0 and args.nchunks > 1:
        # interleave rather than slice: every chunk gets the same mix of caption
        # lengths, so no worker is left with all the long ones
        picks = picks[args.chunk::args.nchunks]
        print(f"chunk {args.chunk}/{args.nchunks}: {len(picks)} captions", flush=True)
    ad = AudioGenAdapter(); ad.lm.eval()
    outdir = os.path.join(REPO, args.outdir); os.makedirs(outdir, exist_ok=True)

    @torch.no_grad()
    def gen(desc, col, J, n):
        m = torch.ones(1, J, device=ad.device)
        if col is not None:
            m[0, col] = 0.0
        seq, _, _ = ad.explainer.generate_with_mask([desc] * n, mask=m)
        return ad.explainer.token_to_audio(seq).cpu()

    t0 = time.time()
    for p in picks:
        path = os.path.join(outdir, f"{p['index']}.pt")
        # MERGE, do not skip. When a method is added to the comparison the caption
        # already exists but is missing that method's arms; skipping the whole file
        # would silently leave the new method with no audio at all.
        blob = torch.load(path, map_location="cpu", weights_only=False) if os.path.exists(path) else {}
        need = [rm for rm in p["removals"] if f"col{rm['col']}" not in blob]
        if "orig" not in blob:
            torch.manual_seed(args.seed0)
            blob["orig"] = gen(p["caption"], None, p["J"], args.seeds)
        if not need and "meta" in blob:
            continue
        for rm in need:
            torch.manual_seed(args.seed0)
            blob[f"col{rm['col']}"] = gen(p["caption"], rm["col"], p["J"], args.seeds)
        blob["meta"] = p
        torch.save(blob, path)
        print(f"  [{p['index']}] +{len(need)} new arms (of {len(p['removals'])})  "
              f"{time.time()-t0:.0f}s", flush=True)
    print(f"\ndone {len(picks)} captions ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
