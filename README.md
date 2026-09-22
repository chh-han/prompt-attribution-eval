# Do Evaluations of Prompt Attribution Agree with the Model's Behavior? A Study in Text-to-Audio Generation

Changheon Han, Anna-Maria Christodoulou, Kıvanç Tatar

Code and data for the paper. We compute the effect of removing words from a
prompt as the drop in the likelihood AudioGen assigns to the audio tokens it
generated from the original prompt, exhaustively for removals of up to four
words, and evaluate four published attribution methods against those effects on
two axes.

## Reproducing the tables

No GPU, no model, no audio classifier. Every table is rebuilt from the
per-caption removal effects in `data/scores/`.

```bash
uv sync                    # CPU dependencies
bash scripts/fetch.sh      # prompt text and the AtMan reference (see below)

bash scripts/tables.sh            # AudioCaps
bash scripts/tables.sh clotho     # Clotho
```

| table | what it prints |
|---|---|
| 1 | displacement of the remaining embeddings when a prompt is re-encoded |
| 2 | contaminated removals, `C(n)` for one to five words |
| 3 | agreement axis, `ρ_n` for removals of two, three and four words |
| 4 | the change in `ρ_n` from each of the three properties of a removal |
| 5 | regeneration axis, under the factual and counterfactual masks |

`data/baseline/` holds the same output, frozen, so a change of code cannot move
a number unnoticed — `md5sum -c data/baseline/MD5SUMS` after any edit.

AudioGenX's row of Table 3 needs that method's learned masks, which we do not
redistribute. Without `--masks DIR` the row is skipped and says so, rather than
being computed on fewer captions.

## Checking the ports

A method appears under its published name only if our implementation matches the
authors' own code, compared on synthetic tensors:

```bash
bash scripts/check.sh      # 15 checks
```

Four of them read the AtMan reference implementation; without it they report
`SKIP`, and a skip is not a pass.

## Re-computing from the model

`data/scores/` was produced on a GPU with AudioGen through audiocraft, and the
audio token sequences `Z` under `$PA_T2A_AUDIOGENX/data/<corpus>/`. Two
environments, because audiocraft pins one `transformers` and PaSST pulls
`timm`/`torchvision` which breaks it: build one from
`requirements-audiogenx.lock`, and one with PaSST for the last two stages.

```bash
# the audio token sequence Z, once per corpus
python -m pa_t2a.exp.groundtruth.gen_corpus_sequences --dataset clotho --n 1045 --chunk 8
# phi and every removal of two words, exhaustively
python -m pa_t2a.exp.groundtruth.removal_two --dataset test --limit 1000 --fp32 \
    --out data/scores/removal_two_test.json
# every removal of three words, in chunks: --chunk 0..7
python -m pa_t2a.exp.groundtruth.removal_three --dataset test --limit 1000 --fp32 \
    --pairs data/scores/removal_two_test.json --chunk 0 --nchunk 8 \
    --out data/scores/removal_three_test_c0of8.json
# four words, exhaustively: --chunk 0..15
python -m pa_t2a.exp.groundtruth.removal_n --dataset test --size 4 \
    --chunk 0 --nchunk 16 --out data/scores/removal_four_test_c0of16.json
# five words, 64 removals per prompt, for C(5) only: --chunk 0..7
python -m pa_t2a.exp.groundtruth.removal_n --dataset test --sizes 5 --samples 64 \
    --min-words 0 --chunk 0 --nchunk 8 --out data/scores/removal_five_test_c0of8.json
# the post-softmax mask, the reference variant of Table 3
python -m pa_t2a.exp.groundtruth.removal_effects --dataset test --limit 1000 \
    --operator post_softmax --out data/scores/postsoftmax_test_1000.json
# Table 1: what re-encoding moves in the words that stay
python -m pa_t2a.exp.groundtruth.embedding_displacement --dataset test --limit 1000 \
    --out data/scores/displacement_test_1000.json
# the published methods' word scores
python -m pa_t2a.exp.attribution.atman_run   --dataset test --limit 1000 --out data/scores/atman_test_1000.json
python -m pa_t2a.exp.attribution.chefer_run  --dataset test --limit 1000 --out data/scores/chefer_test_1000.json
python -m pa_t2a.exp.attribution.gradcam_run --dataset test --limit 1000 --out data/scores/gradcam_test_1000.json
# regeneration axis: select the words, generate again, then read the classifier
python -m pa_t2a.utils.prepare.regen_picks --dataset test
python -m pa_t2a.exp.regeneration.regen_methods_gen --seeds 5 \
    --picks datasets/regen_methods/picks.json --outdir datasets/regen_methods
python -m pa_t2a.exp.regeneration.regen_methods_eval  --dir datasets/regen_methods --out data/scores/regen_methods_test_passt.json
python -m pa_t2a.exp.regeneration.regen_methods_embed --dir datasets/regen_methods --out data/scores/regen_methods_test_embed.json
```

`--fp32` is not optional for the likelihood: `I(j,k)` is a difference of
quantities that are themselves differences of about `1e-3`.

## Layout

```
scripts/          fetch.sh  tables.sh  check.sh

src/pa_t2a/
  model/ methods/ groundtruth/ axes/ adapters/     the library
  corpus.py names.py predictors.py stats.py paths.py

  exp/                          what produced data/scores/
    groundtruth/  removal_two       phi and every pair, exhaustively
                  removal_three     every triple
                  removal_n         any size; four exhaustively, five sampled
                  removal_effects   per-word effects under a chosen operator
                  embedding_displacement          Table 1
                  gen_corpus_sequences            the audio tokens Z
    attribution/  atman_run  chefer_run  gradcam_run
    regeneration/ regen_methods_gen / _eval / _embed,  audioset

  utils/
    tables/       displacement   Table 1      properties    Table 4
                  contamination  Table 2      regeneration  Table 5
                  agreement      Table 3      expansion
    prepare/      captions  regen_picks
  checks/         baseline_equivalence         our ports vs the authors' code

data/scores/      removal_{two,three,four,five}_<corpus>[_c<i>of<n>].json
                  displacement_  postsoftmax_  atman_  chefer_  gradcam_
                  regen_methods_<corpus>_{passt,embed}.json
data/baseline/    the tables, frozen, with MD5SUMS
reference/        the authors' own implementations, the oracle for checks/
```

Only the removal effects carry a size in the name, and the larger sizes were
measured in chunks, hence `_c<i>of<n>`.

## Not in the repository

Model weights, the AudioGen and EnCodec checkpoints, the audio token sequences,
AudioGenX's learned masks, the regenerated audio, and the datasets' audio.

Two things `scripts/fetch.sh` obtains instead, because our MIT licence cannot
cover them:

- **The prompts**, from AudioCaps and Clotho. `content` and `ntok` are computed
  from the words, so the text is needed; only a key and a SHA-256 per prompt are
  stored, in `data/manifest_<corpus>.csv`. The join is on the key, not on row
  order, and all 2,045 hashes are verified. The AudioCaps captions are
  distributed under the MIT License. The Clotho captions are distributed by the
  Audio Research Group at Tampere University under a license limited to
  experimental and non-commercial use.
- **The AtMan reference implementation**, CC BY-NC-SA 4.0. `reference/README.md`
  gives the terms of everything under that directory.

## References

[1] F. Kreuk et al., "AudioGen: Textually guided audio generation," ICLR 2023.

[2] H. Kang, G. Han, Y. Jeong, H. Park, "AudioGenX: Explainability on text-to-audio generative models," AAAI 2025.

[8] K. Koutini, J. Schlüter, H. Eghbal-zadeh, G. Widmer, "Efficient training of audio transformers with patchout," Interspeech 2022.

[9] C. D. Kim, B. Kim, H. Lee, G. Kim, "AudioCaps: Generating captions for audios in the wild," NAACL 2019.

[10] K. Drossos, S. Lipping, T. Virtanen, "Clotho: An audio captioning dataset," ICASSP 2020.

[13] C. Raffel et al., "Exploring the limits of transfer learning with a unified text-to-text transformer," JMLR 2020.

[14] A. Défossez, J. Copet, G. Synnaeve, Y. Adi, "High fidelity neural audio compression," TMLR 2023.

[15] B. Deiseroth et al., "AtMan: Understanding transformer predictions through memory efficient attention manipulation," NeurIPS 2023.

[16] H. Chefer, S. Gur, L. Wolf, "Generic attention-model explainability for interpreting bi-modal and encoder-decoder transformers," ICCV 2021.

[17] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," ICCV 2017.

[18] M. Honnibal, I. Montani, S. Van Landeghem, A. Boyd, "spaCy: Industrial-strength natural language processing in Python," 2020.

[19] T. Kudo, J. Richardson, "SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing," EMNLP 2018.
