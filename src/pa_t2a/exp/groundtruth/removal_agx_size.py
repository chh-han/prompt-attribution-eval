"""Removal effects at the size AudioGenX predicts, for the agreement axis.

Table 3 scores every predictor against D(v) for all removals of exactly n words,
n = 2, 3, 4 for every caption. Here n is the only thing that changes: for each
caption it is the size AudioGenX's own mask predicts,

    share = mean(mask)                 the mask size Table 5 uses, as a share of the prompt
    n     = round(share * L)           L words, clipped to 1 .. L-1

and D(v) is measured exactly as in Table 3: row deletion, the fixed sequence Z,
AudioGen's likelihood. C(L, n) is too large to enumerate at these sizes, so up to
`--samples` distinct subsets are drawn per caption (all of them when there are
fewer), seeded by the caption index.

The removals of one caption are scored in batches: subsets that leave the same
number of tokens share a forward. Each row of the batch is the computation
`Likelihood.removal_effect` does for one subset under `RowDeletion`; the first
caption of every run is scored both ways and the run stops if they differ.

    PYTHONPATH=audiogenX env/audiogen/bin/python -m pa_t2a.exp.groundtruth.removal_agx_size \
        --dataset clotho --chunk 0 --nchunk 32 \
        --out data/paper/scores/removal_agxsize_clotho_c0of32.json
"""

import argparse
import itertools
import json
import os
import re
import time
from math import comb

import numpy as np
import pandas as pd
import torch

from pa_t2a import paths
from pa_t2a.corpus import CORPORA


def word_columns(caption, tokenizer):
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", caption)]
    offsets = tokenizer(caption, return_offsets_mapping=True)["offset_mapping"]
    return [[t for t, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
            for start, end in spans], len(offsets)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="clotho", choices=sorted(CORPORA))
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunk", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from pa_t2a.adapters.audiogen import AudioGenAdapter
    from pa_t2a.model.likelihood import Likelihood
    from pa_t2a.model.operator import RowDeletion
    from pa_t2a.predictors import ExplainerMask

    ds = args.dataset
    n_captions = CORPORA[ds][1]
    data = os.path.join(paths.AUDIOGENX, "data", ds)
    captions = pd.read_csv(os.path.join(data, f"{ds}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data, "sequences.pt"), map_location="cpu")
    masks = ExplainerMask("audiogenx", paths.packed_masks(ds))
    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base")

    adapter = AudioGenAdapter()
    adapter.lm.eval()
    adapter.lm.float()
    f = Likelihood(adapter)
    operator = RowDeletion()

    out = os.path.join(paths.ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    todo = list(range(n_captions))[args.chunk::args.nchunk]
    if args.limit:
        todo = todo[:args.limit]
    rows, t0 = [], time.time()
    for ci in todo:
        caption = captions[ci]
        cols, J = word_columns(caption, tokenizer)
        L = len(cols)
        mask = masks.mask(ci)
        instance = adapter.prepare(caption, sequence=sequences[ci])
        if L < 3 or mask.shape[1] != J or int(instance.n_text) != J:
            continue
        share = float(mask.mean())
        k_tokens = int(round(share * J))                  # Table 5's size, in tokens
        size = min(max(int(round(share * L)), 1), L - 1)
        baseline = f(instance)

        def effect(v):
            return f.removal_effect(instance, operator,
                                    [t for w in v for t in cols[w]], baseline)

        @torch.no_grad()
        def effects(subsets):
            """D(v) for many subsets; rows that keep the same number of tokens are batched."""
            steps_tg, valid = instance.tg, instance.valid
            groups = {}
            for n, v in enumerate(subsets):
                drop = {t for w in v for t in cols[w]}
                groups.setdefault(len(drop), []).append((n, drop))
            out = np.zeros(len(subsets))
            for members in groups.values():
                for a in range(0, len(members), args.batch):
                    part = members[a:a + args.batch]
                    B = len(part)
                    cond = {}
                    for key, (e, m) in instance.cond_tensors.items():
                        keeps = [[i for i in range(e.shape[1]) if i not in drop] for _, drop in part]
                        cond[key] = (torch.cat([e[0:1, k] for k in keeps] + [e[1:2, k] for k in keeps], 0),
                                     torch.cat([m[0:1, k] for k in keeps] + [m[1:2, k] for k in keeps], 0))
                    logits, _ = adapter.lm(instance.seq.repeat(2 * B, 1, 1), conditions=[],
                                           condition_tensors=cond, text_mask=None)
                    c, u = logits.split(B, 0)
                    guided = torch.log_softmax((u + (c - u) * adapter.cfg).float(), dim=-1)
                    steps = guided.shape[2]
                    tg = steps_tg[:, :steps].unsqueeze(0).unsqueeze(-1).expand(B, -1, -1, 1)
                    picked = guided.gather(-1, tg).squeeze(-1)
                    ok = valid[:, :steps]
                    for b, (n, _) in enumerate(part):
                        out[n] = baseline - float(picked[b][ok].mean())
            return out

        d_all = effect(range(L))
        total = comb(L, size)
        if total > args.samples:
            rng = np.random.default_rng(1000 * ci + size)
            seen, subsets = set(), []
            while len(subsets) < args.samples:
                v = tuple(sorted(rng.choice(L, size, replace=False).tolist()))
                if v not in seen:
                    seen.add(v)
                    subsets.append(v)
        else:
            subsets = list(itertools.combinations(range(L), size))
        d = effects(subsets)
        if not rows:
            check = np.asarray([effect(v) for v in subsets[:4]])
            gap = float(np.abs(check - d[:4]).max())
            print(f"  batched vs single removal_effect on caption {ci}: max |diff| {gap:.2e}", flush=True)
            if gap > 1e-4:
                raise SystemExit("batched likelihood differs from Likelihood.removal_effect")
        rows.append({"index": ci, "L": L, "J": J, "share": share, "k_tokens": k_tokens,
                     "size": size, "f_full": baseline, "d_all": d_all,
                     "n_subsets": len(d), "exhaustive": total <= args.samples,
                     "n_contaminated": int((d > d_all).sum()),
                     "subsets": [list(v) for v in subsets],
                     "drops": [float(x) for x in d]})
        if len(rows) % 5 == 0:
            json.dump(rows, open(out, "w"))
            print(f"  {len(rows)} captions, {sum(r['n_subsets'] for r in rows)} subsets, "
                  f"{time.time() - t0:.0f}s", flush=True)
    json.dump(rows, open(out, "w"))
    print(f"\nwrote {out}  captions={len(rows)}  subsets={sum(r['n_subsets'] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
