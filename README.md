# Do Evaluations of Prompt Attribution Agree with the Model's Behavior? A Study in Text-to-Audio Generation

Changheon Han, Anna-Maria Christodoulou, Kıvanç Tatar

Code and data for the paper. The removal effect of a set of words is the drop in
the likelihood AudioGen assigns to the audio tokens it generated from the
original prompt. We compute it exhaustively for removals of up to four words on
AudioCaps and Clotho, and evaluate four attribution methods against it.

## Setup

The only prerequisite is [uv](https://docs.astral.sh/uv/); it brings its own
Python 3.11 and every dependency.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if you do not have it
git clone <this repository> && cd eval-pa-t2a
uv sync --frozen
bash scripts/fetch.sh             # prompt text, AtMan reference; see below
```

No GPU. About 95 MB to clone and 1.2 GB for the environment, mostly CPU torch.

## Tables

Rebuilt from `data/scores/` — no model and no classifier.

```bash
bash scripts/tables.sh            # AudioCaps
bash scripts/tables.sh clotho
```

`data/baseline/` is the same output, frozen: `md5sum -c data/baseline/MD5SUMS`.

AudioGenX's row of Table 3 needs that method's learned masks, which we do not
redistribute; without `--masks DIR` it is skipped rather than computed on fewer
prompts.

## Checking the ports

```bash
bash scripts/check.sh             # 15 checks
```

A method appears under its published name only if this passes. Four checks read
the AtMan reference; without it they report `SKIP`, and a skip is not a pass.

## Re-computing from the model

Needs a GPU, AudioGen through audiocraft, and the audio tokens `Z` under
`$PA_T2A_AUDIOGENX/data/<corpus>/`. Two environments: one from
`requirements-audiogenx.lock`, one with PaSST for the last two commands.

```bash
python -m pa_t2a.exp.groundtruth.gen_corpus_sequences --dataset clotho --n 1045 --chunk 8
python -m pa_t2a.exp.groundtruth.removal_two   --dataset test --limit 1000 --fp32 \
    --out data/scores/removal_two_test.json
python -m pa_t2a.exp.groundtruth.removal_three --dataset test --limit 1000 --fp32 \
    --pairs data/scores/removal_two_test.json --chunk 0 --nchunk 8 \
    --out data/scores/removal_three_test_c0of8.json
python -m pa_t2a.exp.groundtruth.removal_n --dataset test --size 4 \
    --chunk 0 --nchunk 16 --out data/scores/removal_four_test_c0of16.json
python -m pa_t2a.exp.groundtruth.removal_n --dataset test --sizes 5 --samples 64 \
    --min-words 0 --chunk 0 --nchunk 8 --out data/scores/removal_five_test_c0of8.json
python -m pa_t2a.exp.groundtruth.removal_effects --dataset test --limit 1000 \
    --operator post_softmax --out data/scores/postsoftmax_test_1000.json
python -m pa_t2a.exp.groundtruth.embedding_displacement --dataset test --limit 1000 \
    --out data/scores/displacement_test_1000.json
python -m pa_t2a.exp.attribution.atman_run   --dataset test --limit 1000 --out data/scores/atman_test_1000.json
python -m pa_t2a.exp.attribution.chefer_run  --dataset test --limit 1000 --out data/scores/chefer_test_1000.json
python -m pa_t2a.exp.attribution.gradcam_run --dataset test --limit 1000 --out data/scores/gradcam_test_1000.json
python -m pa_t2a.utils.prepare.regen_picks --dataset test
python -m pa_t2a.exp.regeneration.regen_methods_gen --seeds 5 \
    --picks datasets/regen_methods/picks.json --outdir datasets/regen_methods
python -m pa_t2a.exp.regeneration.regen_methods_eval  --dir datasets/regen_methods --out data/scores/regen_methods_test_passt.json
python -m pa_t2a.exp.regeneration.regen_methods_embed --dir datasets/regen_methods --out data/scores/regen_methods_test_embed.json
```

`--chunk i --nchunk n` splits a run; the tables merge the pieces. `--fp32` is not
optional: `I(j,k)` is a difference of quantities that are themselves differences
of about `1e-3`.

## Layout

```
scripts/       fetch.sh  tables.sh  check.sh

src/pa_t2a/
  model/ methods/ groundtruth/ axes/ adapters/    the library
  exp/           what produced data/scores/
    groundtruth/   removal_two  removal_three  removal_n  removal_effects
                   embedding_displacement  gen_corpus_sequences
    attribution/   atman_run  chefer_run  gradcam_run
    regeneration/  regen_methods_gen  regen_methods_eval  regen_methods_embed
  utils/
    tables/        displacement 1  contamination 2  agreement 3
                   properties 4    regeneration 5   expansion
    prepare/       captions  regen_picks
  checks/        baseline_equivalence

data/scores/     removal_{two,three,four,five}_<corpus>[_c<i>of<n>].json
                 displacement_ postsoftmax_ atman_ chefer_ gradcam_
                 regen_methods_<corpus>_{passt,embed}.json
data/baseline/   the tables, frozen, with MD5SUMS
reference/       the authors' own code, the oracle for checks/
```

## Not in the repository

Model weights, checkpoints, audio tokens, AudioGenX's masks, generated audio,
dataset audio. `scripts/fetch.sh` obtains two more, which our MIT licence cannot
cover:

- **The prompts.** We store a key and a SHA-256 per prompt in
  `data/manifest_<corpus>.csv`; the join is on the key, not on row order, and
  all 2,045 hashes are verified. AudioCaps captions are MIT; Clotho captions are
  distributed by Tampere University for experimental, non-commercial use.
- **The AtMan reference implementation**, CC BY-NC-SA 4.0. Terms in
  `reference/README.md`.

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
