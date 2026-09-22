"""AtMan token scores on AudioGen -- the verified port.

Gated by `tests/test_baseline_equivalence.py` (operator vs the authors' code,
6/6) and `gates/probe_atman_hook.py` (wiring on the real checkpoint, 4/4).
Without both, this number does not carry the name.

Two arms, because conceptual suppression is a defining part of the method but
also the part most likely to behave differently on a 15-token caption than on
the long prompts it was designed for:

    atman        suppression_factor 0.1, conceptual suppression ON (reference
                 default: threshold 0.6, factor modified by cosine similarity)
    atman_nc     same, conceptual suppression OFF -- isolates what the
                 neighbourhood step buys

Score for token j = drop in log p(Z|U) per token, the same objective the ground
truth uses. Cost: 2*J forwards per caption.

    python scripts/atman_run.py --dataset test --limit 1000 \
        --out results/scores/atman_test_1000.json
"""
import argparse, json, os, sys, time
import pandas as pd, torch, torch.nn.functional as F
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--factor", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from pa_tta.adapters.audiogen import AudioGenAdapter
    from pa_tta.methods import atman

    d = os.path.join(REPO, "audiogenX", "data", args.dataset)
    caps = pd.read_csv(os.path.join(d, f"{args.dataset}.csv"))["caption"].tolist()
    seqs = torch.load(os.path.join(d, "sequences.pt"), map_location="cpu")
    ad = AudioGenAdapter(); ad.lm.eval(); ad.lm.float()
    atman.install_atman_hook()

    def obj(inst):
        s2 = torch.cat([inst.seq, inst.seq], 0)
        lg, _ = ad.lm(s2, conditions=[], condition_tensors=inst.cond_tensors, text_mask=None)
        c, u = lg.split(1, 0)
        lp = F.log_softmax((u + (c - u) * ad.cfg)[0].float(), -1); S = lp.shape[1]
        t = lp.gather(-1, inst.tg[:, :S].unsqueeze(-1)).squeeze(-1)
        return float(t[inst.valid[:, :S]].mean())

    rows, t0 = [], time.time()
    for ci in range(min(args.limit, len(caps))):
        inst = ad.prepare(caps[ci], sequence=seqs[ci]); J = int(inst.n_text)
        emb = inst.cond_tensors["description"][0][0]
        atman.set_factors(None)
        base = obj(inst)
        rec = {"index": ci, "caption": caps[ci], "J": J, "f_full": base}
        for arm, conc in (("atman", True), ("atman_nc", False)):
            sc = []
            for j in range(J):
                atman.set_factors(atman.suppression_factors(
                    J, j, embeddings=emb, factor=args.factor,
                    threshold=args.threshold, conceptual=conc))
                sc.append(base - obj(inst))
            rec[arm] = sc
        # how many neighbours the conceptual step pulled in, per token
        sim = atman.similarity_matrix(emb)
        rec["n_neighbours"] = [int((sim[j] >= args.threshold).sum()) - 1 for j in range(J)]
        atman.set_factors(None)
        rows.append(rec)
        if ci < 3 or ci % 50 == 0:
            print(f"  [{ci}] J={J} nb/token={sum(rec['n_neighbours'])/J:.1f} "
                  f"{time.time()-t0:.0f}s", flush=True)
        if args.out and len(rows) % 20 == 0:
            json.dump(rows, open(args.out, "w"))
    if args.out:
        json.dump(rows, open(args.out, "w")); print(f"\nwrote {args.out} n={len(rows)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
