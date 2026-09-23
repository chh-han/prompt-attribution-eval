# Do Evaluations of Prompt Attribution Agree with the Model's Behavior? A Study in Text-to-Audio Generation

Changheon Han, Anna-Maria Christodoulou, Kıvanç Tatar

Code and data for the paper. The removal effect of a set of words is the drop in
the likelihood AudioGen assigns to the audio tokens it generated from the
original prompt. We compute it exhaustively for removals of up to four words on
AudioCaps and Clotho, and evaluate four attribution methods against it on two
axes.

![Prompt attribution estimates each word's contribution to the model's prediction. Those scores are evaluated in two ways: (A) the drop in likelihood of the model's initial prediction, (B) the change in classifier probability on decoded audio.](figure.png)

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
python -m spacy download en_core_web_sm
bash scripts/fetch.sh
```

## Tables

```bash
bash scripts/tables.sh            # AudioCaps
bash scripts/tables.sh clotho
```

CPU only, rebuilt from `data/scores/`. `data/baseline/` is the same output,
frozen: `md5sum -c data/baseline/MD5SUMS`.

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
