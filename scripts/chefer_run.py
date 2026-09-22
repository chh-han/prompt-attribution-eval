"""Chefer (encoder-decoder) token scores on AudioGen -- the verified port.

Primitives are checked against the authors' DETR generator by
`tests/test_baseline_equivalence.py` (12/12). This script adds the gates that a
synthetic test cannot give: that the capture sees every layer, that gradients
actually arrive, and that the rollout produces something non-degenerate on the
real checkpoint.

    python scripts/chefer_run.py --dataset test --verify
    python scripts/chefer_run.py --dataset test --limit 1000 \
        --out results/scores/chefer_test_1000.json
"""
import argparse, json, os, sys, time
import pandas as pd, torch, torch.nn.functional as F
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
HEAD_SPECIAL, TAIL_SPECIAL = 4, 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from pa_tta.adapters.audiogen import AudioGenAdapter
    from pa_tta.methods import chefer as CH

    d = os.path.join(REPO, "audiogenX", "data", args.dataset)
    caps = pd.read_csv(os.path.join(d, f"{args.dataset}.csv"))["caption"].tolist()
    seqs = torch.load(os.path.join(d, "sequences.pt"), map_location="cpu")
    ad = AudioGenAdapter(); ad.lm.eval(); ad.lm.float()
    n_layers = len(ad.lm.transformer.layers)

    def run(inst):
        """forward+backward with capture -> (per-layer self cams, cross cams)."""
        with CH.capture_attention() as store:
            s2 = torch.cat([inst.seq, inst.seq], 0)
            lg, _ = ad.lm(s2, conditions=[], condition_tensors=inst.cond_tensors,
                          text_mask=None)
            c, u = lg.split(1, 0)
            lp = F.log_softmax((u + (c - u) * ad.cfg)[0].float(), -1); S = lp.shape[1]
            t = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)
            L = t[inst.valid[:, :S]].mean()
            ad.lm.zero_grad(set_to_none=True)
            L.backward()
            out = {}
            for k in ("self", "cross"):
                out[k] = [(w.detach()[:1], (w.grad if w.grad is not None else
                                            torch.zeros_like(w)).detach()[:1])
                          for w in store[k]]
        return out, float(L)

    if args.verify:
        inst = ad.prepare(caps[0], sequence=seqs[0]); J = int(inst.n_text)
        got, _ = run(inst)
        fails = []
        print(f"  layers: self={len(got['self'])} cross={len(got['cross'])} "
              f"(expect {n_layers} each)")
        if len(got["self"]) != n_layers or len(got["cross"]) != n_layers:
            fails.append("capture count")
        ss, sc = got["self"][0][0].shape, got["cross"][0][0].shape
        print(f"  shapes: self={tuple(ss)}  cross={tuple(sc)}  (J={J})")
        if sc[-1] != J: fails.append("cross key dim != J")
        if ss[-1] != ss[-2]: fails.append("self not square")
        gz = [float(g.abs().max()) for _, g in got["cross"]]
        print(f"  cross grads: nonzero layers = {sum(x > 0 for x in gz)}/{n_layers}")
        if sum(x > 0 for x in gz) < n_layers: fails.append("missing grads")
        self_cams = [CH.avg_heads(a, g) for a, g in got["self"]]
        cross_cams = [CH.avg_heads(a, g) for a, g in got["cross"]]
        R = CH.relevance(self_cams, cross_cams)
        print(f"  R_q_i: shape={tuple(R.shape)} finite={bool(torch.isfinite(R).all())} "
              f"max={float(R.abs().max()):.3e} nonzero_cols={int((R.abs().sum(0)>0).sum())}/{J}")
        if not torch.isfinite(R).all() or float(R.abs().max()) == 0:
            fails.append("degenerate relevance")
        Rrev = CH.relevance(self_cams, cross_cams[::-1])
        same = bool(torch.allclose(R, Rrev, atol=1e-8))
        print(f"  order-dependent (rollout, not a sum): {not same}")
        if same: fails.append("order independent")
        print(f"\n{'ALL GATES PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
        return 1 if fails else 0

    rows, t0 = [], time.time()
    for ci in range(min(args.limit, len(caps))):
        inst = ad.prepare(caps[ci], sequence=seqs[ci]); J = int(inst.n_text)
        got, base = run(inst)
        R = CH.relevance([CH.avg_heads(a, g) for a, g in got["self"]],
                         [CH.avg_heads(a, g) for a, g in got["cross"]])
        T = R.shape[0]
        keep = torch.ones(T, dtype=torch.bool); keep[:HEAD_SPECIAL] = False
        keep[T - TAIL_SPECIAL:] = False
        rows.append({"index": ci, "caption": caps[ci], "J": J, "f_full": base,
                     "chefer": R[keep].mean(0).cpu().tolist()})
        del got, R
        torch.cuda.empty_cache()
        if ci < 3 or ci % 50 == 0:
            print(f"  [{ci}] J={J} {time.time()-t0:.0f}s", flush=True)
        if args.out and len(rows) % 20 == 0:
            json.dump(rows, open(args.out, "w"))
    if args.out:
        json.dump(rows, open(args.out, "w")); print(f"\nwrote {args.out} n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
