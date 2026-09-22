# Do Evaluations of Prompt Attribution Agree with the Model's Behavior? A Study in Text-to-Audio Generation

Code and measurements for the paper. Attribution methods get compared against
each other, but there is nothing to compare them *to*. In text-to-audio
generation that reference can be computed: AudioGen is autoregressive, so the
likelihood of a fixed generated sequence is exact, and captions are short enough
to enumerate every one- and two-word removal rather than sample it.

```
f(v)  = log p_AudioGen(Z | U_v)     Z is the sequence the original caption generated
D(v)  = f(empty) - f(v)             phi(j) = D(j),  I(j,k) = D(j,k) - D(j) - D(k)
```

`U_v` deletes the key/value rows of the removed words from cross-attention.
Corpora: AudioCaps test (1000 captions) and Clotho evaluation (1045).

## Reproducing the tables

No GPU, no model, no audio classifier — every table is rebuilt from the
per-caption measurements in `data/scores/`.

```bash
uv sync                    # CPU dependencies
bash scripts/fetch.sh      # caption text and the AtMan reference (see below)

bash scripts/tables.sh            # AudioCaps
bash scripts/tables.sh clotho     # Clotho
```

That prints, in order: the agreement axis under both aggregation conventions and
again against removals of exactly three and four words; the regeneration axis;
the order-1/2/3 expansion with the Möbius check and the additive R²; and the
contamination rate at each removal size.

`data/baseline/` holds the same output, frozen, so a change of code cannot move
a number unnoticed — `md5sum -c data/baseline/MD5SUMS` after any edit. The
AudioGenX row needs that method's explainer masks, which are not redistributed;
without `--masks DIR` the row is skipped and says so rather than being computed
on fewer captions.

## Checking the ports

A method is reported under its published name only if our implementation matches
the authors' own code, on synthetic tensors:

```bash
bash scripts/check.sh      # 15 checks
```

Four of them read the AtMan reference; without it they report `SKIP`, and a skip
is not a pass. Two earlier ports failed this check — a post-softmax zeroing
labelled "AtMan", and a rollout-free layer sum labelled "Chefer".

## Re-measuring from the model

`data/scores/` was produced on a GPU with AudioGen through audiocraft and the
fixed EnCodec targets under `$PA_TTA_AUDIOGENX/data/<corpus>/`. Two
environments, because audiocraft pins one `transformers` and PaSST pulls
`timm`/`torchvision` which breaks it: build one from
`requirements-audiogenx.lock`, and one with PaSST for the two stages marked.

```bash
# the fixed target Z, once per corpus
python -m pa_tta.exp.groundtruth.gen_corpus_sequences --dataset clotho --n 1045 --chunk 8
# phi and the per-step profiles
python -m pa_tta.exp.groundtruth.contextcite_loo --dataset test --limit 200 \
    --out data/scores/ctxcite_test_200.json
# exhaustive pairs -- fp32 is not optional, the fp16 floor is the same order as
# the median interaction
python -m pa_tta.exp.groundtruth.ctxcite_pairs --dataset test --limit 1000 --fp32 \
    --out data/scores/ctxpairs_test_1000_fp32.json
# exhaustive triples, in chunks: --chunk 0..7
python -m pa_tta.exp.groundtruth.ctxcite_triples --dataset test --limit 1000 --fp32 \
    --pairs data/scores/ctxpairs_test_1000_fp32.json --chunk 0 --nchunk 8 \
    --out data/scores/ctxtriples_test_c0of8.json
# size four exhaustively, in chunks: --chunk 0..15
python -m pa_tta.exp.groundtruth.measure_removals --dataset test --size 4 \
    --chunk 0 --nchunk 16 --out data/scores/removals_test_k4_c0of16.json
# size five, 64 subsets per caption
python -m pa_tta.exp.groundtruth.measure_removals --dataset test --sizes 5 --samples 64 \
    --min-words 0 --chunk 0 --nchunk 16 --out data/scores/size5_test_c0of16.json
# the post-softmax removal operator
python -m pa_tta.exp.groundtruth.measure_effects --dataset test --limit 1000 \
    --operator post_softmax --out data/scores/eq2occl_test_1000.json
# the three methods
python -m pa_tta.exp.attribution.atman_run   --dataset test --limit 1000 --out data/scores/atman_test_1000.json
python -m pa_tta.exp.attribution.chefer_run  --dataset test --limit 1000 --out data/scores/chefer_test_1000.json
python -m pa_tta.exp.attribution.gradcam_run --dataset test --limit 1000 --out data/scores/gradcam_test_1000.json
# what re-encoding moves in the words that were NOT removed
python -m pa_tta.exp.diagnostics.ctxcite_armA_collateral --dataset test --limit 1000 \
    --out data/scores/armA_test_1000.json
# regeneration axis: pick the words, generate, then score  [PaSST for the last two]
python -m pa_tta.utils.prepare.regen_picks --dataset test
python -m pa_tta.exp.regeneration.regen_methods_gen --seeds 5 \
    --picks datasets/regen_methods/picks.json --outdir datasets/regen_methods
python -m pa_tta.exp.regeneration.regen_methods_eval  --dir datasets/regen_methods --out data/scores/regen_methods_passt.json
python -m pa_tta.exp.regeneration.regen_methods_embed --dir datasets/regen_methods --out data/scores/regen_methods_embed.json
```

Two further checks need the model, and confirm the library still computes what
those programs do:

```bash
python -m pa_tta.checks.operator_equivalence --dataset test --limit 10
python -m pa_tta.checks.atman_hook
```

## Layout

```
src/pa_tta/
  model/ methods/ groundtruth/ axes/ adapters/    the library
  corpus.py names.py predictors.py stats.py paths.py
  exp/            the experiments, each writing one kind of file in data/scores/
    groundtruth/  the removal effects: phi, exact pairs, triples, sizes 4 and 5
    attribution/  AtMan, Chefer, Grad-CAM on the same captions
    regeneration/ delete the named word, generate again, classify
    diagnostics/  what the design choices cost: arm A, the fp16 floor, large v
  utils/
    tables/       the four table programs
    prepare/      caption fetch, candidate selection
  checks/         does our AtMan equal the authors' AtMan, and does the library
                  still compute what the experiments computed
scripts/          bash entry points: fetch, tables, check
data/scores/      the per-caption measurements every table is built from
data/baseline/    the same tables, frozen, with MD5SUMS
reference/        the authors' own implementations, the oracle for checks/
```

`data/scores/curve_*` is measured but no table prints it: contamination at sizes
one to eight on a caption set held fixed at 546 and 919, so the sizes compare
like with like where the per-size table's sample shrinks.

## Not in the repository

Model weights, the AudioGen/EnCodec checkpoints, the fixed EnCodec targets, the
AudioGenX explainer masks, the generated audio, and the corpus audio.

Two things `scripts/fetch.sh` obtains instead, because this repository's MIT
licence cannot cover them. **Captions**: only a key and a SHA-256 per caption are
stored, in `data/manifest_<corpus>.csv`; the join is on the key, not on row
order, and all 2,045 hashes are verified. AudioCaps is academic-use-only and
Clotho's captions are non-commercial. **The AtMan reference implementation**,
CC BY-NC-SA 4.0. `reference/README.md` carries the terms of everything under it.

## References

AudioGen — F. Kreuk et al., *AudioGen: Textually Guided Audio Generation*, ICLR 2023.

AudioGenX — H. Kim et al., *AudioGenX: Explainability on Text-to-Audio Generative Models*, 2025.

AtMan — B. Deiseroth et al., *AtMan: Understanding Transformer Predictions Through Memory Efficient Attention Manipulation*, NeurIPS 2023.

Chefer et al. — *Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers*, ICCV 2021.

Grad-CAM for transformers — Chefer et al., *Transformer Interpretability Beyond Attention Visualization*, CVPR 2021.

ContextCite — B. Cohen-Wang et al., *ContextCite: Attributing Model Generation to Context*, NeurIPS 2024.

AudioCaps — C. D. Kim et al., *AudioCaps: Generating Captions for Audios in The Wild*, NAACL-HLT 2019.

Clotho — K. Drossos, S. Lipping, T. Virtanen, *Clotho: An Audio Captioning Dataset*, ICASSP 2020.

PaSST — K. Koutini et al., *Efficient Training of Audio Transformers with Patchout*, Interspeech 2022.
