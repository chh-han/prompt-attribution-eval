"""STAGE A-0 (CPU) -- each method picks the words it would delete.

Same candidate set the preregistration fixed (single-piece, phi>0 NOUNs, >=2 per
caption), so length and part of speech are matched for every method and the
contrast cannot be re-derived from the content/function prior.

Emits, per caption, each method's (top, bottom) pick and the DISTINCT set of
columns to generate -- methods agree on the top word 43% of the time, and a
shared pool avoids generating the same ablation twice.

    python -m pa_t2a.utils.prepare.single_word_picks --dataset test --out picks.json
"""
import argparse, json, os, re
import numpy as np, torch

from pa_t2a import paths
from pa_t2a.corpus import CORPORA, Corpus
FUNC = {"DET","ADP","CCONJ","SCONJ","AUX","PRON","PART","PUNCT"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test", choices=sorted(CORPORA))
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--skip", type=int, default=100)
    ap.add_argument("--out", default="work/single_word/picks.json")
    ap.add_argument("--masks", default=None,
                    help="AudioGenX masks, the explainer's <ds>_fast directory or a packed "
                         ".npz; default: the packed masks of the score set in use")
    args = ap.parse_args()
    from pa_t2a.predictors import ExplainerMask
    masks = ExplainerMask("audiogenx", os.path.join(
        paths.ROOT, args.masks) if args.masks else paths.packed_masks(args.dataset))
    import spacy
    from transformers import AutoTokenizer
    nlp = spacy.load("en_core_web_sm")
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")
    DS = args.dataset
    N = CORPORA[DS][1]
    corpus = Corpus.load(DS)          # for the caption text, which the scores omit
    P = {r["index"]: r for r in
         json.load(open(os.path.join(paths.SCORES, CORPORA[DS][0])))}
    C = {r["index"]: r for r in json.load(open(f'{paths.SCORES}/chefer_{DS}_{N}.json'))}
    # AtMan (original defaults) and Grad-CAM-a join the regeneration axis: under
    # the "results depend on the evaluation" framing, an operator that shares ours
    # is EVIDENCE, not a confound; the preregistration says so.
    A = {r["index"]: r for r in json.load(open(f'{paths.SCORES}/atman_{DS}_{N}.json'))}
    G = {r["index"]: r for r in json.load(open(f'{paths.SCORES}/gradcam_{DS}_{N}.json'))}

    picks = []
    for ci in sorted(P):
        if ci not in C or ci not in A or ci not in G: continue
        r = P[ci]; cap = corpus.caption(ci); d1 = np.asarray(r["d1"], float)
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", cap)]
        enc = tok(cap, return_offsets_mapping=True); offs = enc["offset_mapping"]
        if len(offs) != C[ci]["J"] or len(d1) != len(spans): continue
        cols = [[i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
                for s, e in spans]
        doc = nlp(cap); pos = []
        for s, e in spans:
            h = [t.pos_ for t in doc if t.idx < e and t.idx + len(t.text) > s]
            pos.append(h[0] if h else "X")
        cand = [i for i in range(len(spans))
                if len(cols[i]) == 1 and pos[i] == "NOUN" and d1[i] > 0]
        if len(cand) < 2: continue
        # A caption without its mask raises rather than dropping out: a silent skip
        # builds the axis on whichever captions happened to have finished.
        M = masks.mask(ci)
        if M.shape[1] != len(offs): continue
        k = np.ones(M.shape[0], bool); k[:4] = False; k[M.shape[0]-2:] = False
        agx = np.array([M[k][:, cols[i]].mean() for i in range(len(spans))])
        ch = np.asarray(C[ci]["chefer"], float)
        chw = np.array([ch[cols[i][0]] for i in range(len(spans))])
        cont = np.array([0. if p in FUNC else 1. for p in pos])
        at = np.asarray(A[ci]["atman"], float)      # original defaults, conceptual ON
        ga = np.asarray(G[ci]["gradcam_a"], float)
        # Grad-CAM-e was left out of the first regeneration run with no recorded
        # reason -- an omission, not a decision (the scores were already in the
        # same file). It matters because the two variants swap order between
        # corpora on the agreement axis (AC 21.0 vs 19.5, Cl 20.2 vs 24.4), so
        # "one representative variant" is not supported by the data.
        ge = np.asarray(G[ci]["gradcam_e"], float)
        atw = np.array([at[cols[i]].sum() for i in range(len(spans))])
        gaw = np.array([ga[cols[i]].sum() for i in range(len(spans))])
        gew = np.array([ge[cols[i]].sum() for i in range(len(spans))])
        scores = {"phi": d1, "chefer": chw, "agx": agx, "content": cont,
                  "atman": atw, "gradcam_a": gaw, "gradcam_e": gew}
        rec = {"index": ci, "caption": cap, "J": len(offs), "methods": {}}
        colset = {}
        for nm, sc in scores.items():
            hi = max(cand, key=lambda i: sc[i]); lo = min(cand, key=lambda i: sc[i])
            rec["methods"][nm] = {
                "top_word": cap[spans[hi][0]:spans[hi][1]], "top_col": cols[hi][0],
                "bot_word": cap[spans[lo][0]:spans[lo][1]], "bot_col": cols[lo][0],
                "same": hi == lo}
            colset[cols[hi][0]] = cap[spans[hi][0]:spans[hi][1]]
            colset[cols[lo][0]] = cap[spans[lo][0]:spans[lo][1]]
        rec["removals"] = [{"col": c, "word": w} for c, w in sorted(colset.items())]
        picks.append(rec)
        if len(picks) >= args.n + args.skip: break
    picks = picks[args.skip:]
    nd = np.mean([len(p["removals"]) for p in picks])
    print(f"selected {len(picks)} captions (skipped first {args.skip})")
    print(f"  distinct removals/caption: mean={nd:.2f}  -> {len(picks)*(1+nd):.0f} arms x 5 seeds")
    for nm in ("phi", "chefer", "agx", "content"):
        same = np.mean([p["methods"][nm]["same"] for p in picks])
        print(f"  {nm:<8} top==bottom in {100*same:.0f}% of captions")
    for a, b in (("chefer", "agx"), ("phi", "chefer"), ("phi", "agx"), ("chefer", "content")):
        d = np.mean([p["methods"][a]["top_col"] != p["methods"][b]["top_col"]
                     or p["methods"][a]["bot_col"] != p["methods"][b]["bot_col"] for p in picks])
        print(f"  {a} vs {b}: picks differ in {100*d:.0f}% (that is the effective n)")
    path = os.path.join(paths.ROOT, args.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(picks, open(path, "w")); print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
