# Do Evaluations of Prompt Attribution Agree with the Model's Behavior? A Study in Text-to-Audio Generation

## Setup

Python 3.11 or newer, and no GPU. About 95 MB to clone and 1.2 GB for the
environment, mostly torch.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
python -m spacy download en_core_web_sm      # only for the `content` row
bash scripts/fetch.sh                        # prompt text, AtMan reference; see below
```

The extra index gets the CPU build of torch; without it pip pulls the CUDA one,
which is several times larger and unnecessary here.

With [uv](https://docs.astral.sh/uv/) instead, `uv sync --frozen --group
spacy-model` installs the exact versions in `uv.lock`, including the CPU torch
wheel and the spaCy model, and `uv run bash scripts/tables.sh` runs any of the
commands below.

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

Needs a GPU and two environments, because audiocraft pins a `transformers` that
PaSST's torchvision breaks: one from `requirements-audiogenx.lock`, one with
PaSST. Point the script at both.

```bash
PY_AUDIOGEN=/path/to/audiocraft-env/bin/python \
PY_PASST=/path/to/passt-env/bin/python \
PA_T2A_AUDIOGENX=/path/to/audiogenX \
bash scripts/measure.sh test        # or clotho
```

That rewrites every file in `data/scores/` for one corpus, in the order they
depend on each other. It takes days on one GPU; the chunk loops inside are
independent, so split them across machines if you have them.

## Layout

```
scripts/       fetch.sh  tables.sh  check.sh  measure.sh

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

[3] K. Koutini, J. Schlüter, H. Eghbal-zadeh, G. Widmer, "Efficient training of audio transformers with patchout," Interspeech 2022.

[4] C. D. Kim, B. Kim, H. Lee, G. Kim, "AudioCaps: Generating captions for audios in the wild," NAACL 2019.

[5] K. Drossos, S. Lipping, T. Virtanen, "Clotho: An audio captioning dataset," ICASSP 2020.

[6] C. Raffel et al., "Exploring the limits of transfer learning with a unified text-to-text transformer," JMLR 2020.

[7] A. Défossez, J. Copet, G. Synnaeve, Y. Adi, "High fidelity neural audio compression," TMLR 2023.

[8] B. Deiseroth et al., "AtMan: Understanding transformer predictions through memory efficient attention manipulation," NeurIPS 2023.

[9] H. Chefer, S. Gur, L. Wolf, "Generic attention-model explainability for interpreting bi-modal and encoder-decoder transformers," ICCV 2021.

[10] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," ICCV 2017.
