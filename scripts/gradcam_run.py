"""Grad-CAM-a / Grad-CAM-e token scores on AudioGen (verified port).

-a : last cross-attention layer, alpha = globally pooled gradient per head.
-e : same recipe on the text embeddings feeding cross-attention.

Gated by tests/test_baseline_equivalence.py. `--verify` adds the real-model
checks a synthetic test cannot give.

    python scripts/gradcam_run.py --dataset test --verify
    python scripts/gradcam_run.py --dataset test --limit 1000 \
        --out results/scores/gradcam_test_1000.json
"""
import argparse, json, os, sys, time
import pandas as pd, torch, torch.nn.functional as F
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from pa_tta.adapters.audiogen import AudioGenAdapter
    from pa_tta.methods import chefer as CH
    from pa_tta.methods import gradcam as GC

    d = os.path.join(REPO, "audiogenX", "data", args.dataset)
    caps = pd.read_csv(os.path.join(d, f"{args.dataset}.csv"))["caption"].tolist()
    seqs = torch.load(os.path.join(d, "sequences.pt"), map_location="cpu")
    ad = AudioGenAdapter(); ad.lm.eval(); ad.lm.float()

    def run(inst):
        """forward+backward; returns last-layer cross A/dA and embedding E/dE."""
        cond = {k: (e.clone().requires_grad_(True), m)
                for k, (e, m) in inst.cond_tensors.items()}
        with CH.capture_attention() as store:
            s2 = torch.cat([inst.seq, inst.seq], 0)
            lg, _ = ad.lm(s2, conditions=[], condition_tensors=cond, text_mask=None)
            c, u = lg.split(1, 0)
            lp = F.log_softmax((u + (c - u) * ad.cfg)[0].float(), -1); S = lp.shape[1]
            t = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)
            L = t[inst.valid[:, :S]].mean()
            ad.lm.zero_grad(set_to_none=True)
            L.backward()
            w = store["cross"][-1]                       # LAST layer
            A = w.detach()[0]                            # (H,T,J) conditional half
            dA = (w.grad if w.grad is not None else torch.zeros_like(w)).detach()[0]
        E = cond["description"][0]
        return A, dA, E.detach()[0], E.grad.detach()[0], float(L), len(store["cross"])

    if args.verify:
        inst = ad.prepare(caps[0], sequence=seqs[0]); J = int(inst.n_text)
        A, dA, E, dE, _, nl = run(inst)
        fails = []
        print(f"  last-layer cross A={tuple(A.shape)} dA nonzero={float(dA.abs().max()):.3e} "
              f"(layers captured {nl})")
        print(f"  embedding E={tuple(E.shape)} dE nonzero={float(dE.abs().max()):.3e}")
        if float(dA.abs().max()) == 0: fails.append("no attention grad")
        if float(dE.abs().max()) == 0: fails.append("no embedding grad")
        a = GC.cam_from_attention(A, dA); e = GC.cam_from_embedding(E, dE)
        print(f"  cam_a={tuple(a.shape)} range[{float(a.min()):.3f},{float(a.max()):.3f}] "
              f"nonzero={int((a>0).sum())}/{J}")
        print(f"  cam_e={tuple(e.shape)} range[{float(e.min()):.3f},{float(e.max()):.3f}] "
              f"nonzero={int((e>0).sum())}/{J}")
        if a.shape[0] != J or e.shape[0] != J: fails.append("shape != J")
        if int((a > 0).sum()) == 0 or int((e > 0).sum()) == 0: fails.append("all-zero cam")
        print(f"\n{'ALL GATES PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
        return 1 if fails else 0

    rows, t0 = [], time.time()
    for ci in range(min(args.limit, len(caps))):
        inst = ad.prepare(caps[ci], sequence=seqs[ci]); J = int(inst.n_text)
        A, dA, E, dE, base, _ = run(inst)
        rows.append({"index": ci, "caption": caps[ci], "J": J, "f_full": base,
                     "gradcam_a": GC.cam_from_attention(A, dA).cpu().tolist(),
                     "gradcam_e": GC.cam_from_embedding(E, dE).cpu().tolist()})
        del A, dA, E, dE
        torch.cuda.empty_cache()
        if ci < 3 or ci % 100 == 0: print(f"  [{ci}] {time.time()-t0:.0f}s", flush=True)
        if args.out and len(rows) % 50 == 0: json.dump(rows, open(args.out, "w"))
    if args.out:
        json.dump(rows, open(args.out, "w")); print(f"\nwrote {args.out} n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
