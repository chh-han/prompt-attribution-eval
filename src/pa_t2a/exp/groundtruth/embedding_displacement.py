"""Table 1: how far the remaining embeddings move when a prompt is re-encoded.

Eq. (1) removes a word by deleting its key and value rows at every
cross-attention layer, so the embeddings of the words that stay are the ones
computed from the original prompt, unchanged. The alternative is to delete the
word from the string and encode the ablated prompt; because the text encoder is
bidirectional, that also moves the words that stay, and the removal effect would
then mix the removed word with the re-encoding of everything else.

This measures that movement, which is why the definition is the one it is.

For each prompt and each word, the word is deleted from the string, the prompt
is encoded again, and the surviving words' embeddings are compared with their
originals:

    dist       Euclidean distance between the two embeddings of a surviving word
    ||a||      the original embedding's own length
    dist/||a|| the relative displacement, which is what Table 1 reports

The medians are taken over surviving words, not over prompts, and the relative
displacement is the median of the per-word ratio rather than the ratio of the
two medians: the two differ, and the second is not what a reader would compute.

`retok` counts surviving words whose token count changed, which would leave no
row-to-row correspondence to compare at all. It is zero on both datasets.

    python -m pa_t2a.exp.groundtruth.embedding_displacement --dataset test \
        --limit 1000 --out data/paper/scores/displacement_test_1000.json
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch

from pa_t2a import paths


def delete_span(caption: str, start: int, end: int) -> str:
    """Delete caption[start:end] and exactly one adjacent space, as a user would."""
    if end < len(caption) and caption[end] == " ":
        return caption[:start] + caption[end + 1:]
    if start > 0 and caption[start - 1] == " ":
        return caption[:start - 1] + caption[end:]
    return caption[:start] + caption[end:]


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--model", default="facebook/audiogen-medium")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from pa_t2a.adapters.audiogen import AudioGenAdapter

    data_dir = os.path.join(paths.AUDIOGENX, "data", args.dataset)
    captions = pd.read_csv(os.path.join(data_dir, f"{args.dataset}.csv"))["caption"].tolist()
    sequences = torch.load(os.path.join(data_dir, "sequences.pt"), map_location="cpu")

    adapter = AudioGenAdapter(model_name=args.model)
    adapter.lm.eval()
    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base")

    def encode(caption, sequence):
        instance = adapter.prepare(caption, sequence=sequence)
        embeddings = instance.cond_tensors["description"][0][0].float()
        offsets = tokenizer(caption, return_offsets_mapping=True)["offset_mapping"]
        return embeddings, offsets

    def word_columns(offsets, spans):
        return [[i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
                for start, end in spans]

    rows, skipped, t0 = [], 0, time.time()
    for ci in range(min(args.limit, len(captions))):
        caption = captions[ci]
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", caption)]
        if len(spans) < 3:
            skipped += 1
            continue
        original, offsets = encode(caption, sequences[ci])
        if len(offsets) != original.shape[0]:
            skipped += 1
            continue
        cols = word_columns(offsets, spans)

        record = {"index": ci, "n_words": len(spans), "per_removal": []}
        for j in range(len(spans)):
            ablated = delete_span(caption, *spans[j])
            spans2 = [(m.start(), m.end()) for m in re.finditer(r"\S+", ablated)]
            if len(spans2) != len(spans) - 1:
                continue
            after, offsets2 = encode(ablated, sequences[ci])
            if len(offsets2) != after.shape[0]:
                continue
            cols2 = word_columns(offsets2, spans2)

            survivors = [w for w in range(len(spans)) if w != j]
            retok, dist, norm = 0, [], []
            for position, w in enumerate(survivors):
                before_cols, after_cols = cols[w], cols2[position]
                if len(before_cols) != len(after_cols):
                    retok += 1
                    continue
                a, b = original[before_cols], after[after_cols]
                dist.extend((a - b).norm(dim=-1).tolist())
                norm.extend(a.norm(dim=-1).tolist())
            record["per_removal"].append({
                "word": j, "n_survivors": len(survivors), "n_retokenised": retok,
                "dist": dist, "nrm": norm})
        if record["per_removal"]:
            rows.append(record)
        if ci % 100 == 0:
            print(f"  [{ci}]  {time.time() - t0:.0f}s", flush=True)

    dist = np.concatenate([np.asarray(r["dist"]) for row in rows
                           for r in row["per_removal"] if r["dist"]])
    norm = np.concatenate([np.asarray(r["nrm"]) for row in rows
                           for r in row["per_removal"] if r["nrm"]])
    retok = sum(r["n_retokenised"] for row in rows for r in row["per_removal"])
    surv = sum(r["n_survivors"] for row in rows for r in row["per_removal"])

    print(f"\n{'=' * 70}\nEMBEDDING DISPLACEMENT -- {args.dataset}   "
          f"captions={len(rows)} (skipped {skipped})   surviving words={surv}")
    print(f"  re-tokenised surviving words   {retok} of {surv}")
    print(f"  median Euclidean distance      {np.median(dist):.3f}")
    print(f"  median embedding length        {np.median(norm):.3f}")
    print(f"  median relative displacement   {100 * np.median(dist / norm):.1f}%")
    print("\n  Under Eq. (1) all of these are exactly zero: the embeddings of the\n"
          "  words that stay are the ones computed from the original prompt.")

    if args.out:
        json.dump({"dataset": args.dataset, "n_captions": len(rows),
                   "n_surviving_words": surv, "n_retokenised": retok,
                   "median_distance": float(np.median(dist)),
                   "median_norm": float(np.median(norm)),
                   "median_relative_displacement": float(np.median(dist / norm)),
                   "rows": rows}, open(args.out, "w"))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
