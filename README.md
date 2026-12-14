# Do Evaluations of Prompt Attribution Agree with the Model's Behavior? A Study in Text-to-Audio Generation

![Prompt attribution estimates each word's contribution to the model's prediction. Those scores are evaluated in two ways: (A) the drop in likelihood of the model's initial prediction, (B) the change in classifier probability on decoded audio.](figure.png)

## Setup

Python 3.11 or newer,

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
python -m spacy download en_core_web_sm      # only for the `content` row
bash scripts/fetch.sh                        # prompt text, AtMan reference; see below
```

## Layout

```
src/pa_t2a/
  model/ adapters/       AudioGen's likelihood and the removal operators
  groundtruth/ axes/     removal effects, contamination, the agreement and regeneration axes
  methods/               ports of AtMan, Chefer et al. and Grad-CAM
  exp/                   GPU stages: groundtruth/, attribution/, regeneration/
  utils/tables/          one module per table
  utils/prepare/         captions, picks, packing masks and sequences
  checks/                the ports against the authors' own code
scripts/                 fetch, tables, baseline, check, build_envs, setup_audiogenx, measure
third_party/audiogenx/   the patches applied to AudioGenX
reference/               the authors' implementations, the oracle for the checks
data/                    see "Data"
```

## Tables

Rebuilt from the committed per-caption scores — no model and no classifier.

```bash
bash scripts/tables.sh            # AudioCaps
bash scripts/tables.sh clotho
bash scripts/tables.sh redraw     # the second AudioCaps draw, see "Data" below
```

| paper | module (`pa_t2a.utils.tables.*`) | AudioCaps | Clotho |
|---|---|---|---|
| Table 1, re-encoding displacement | `displacement` | ✓ | ✓ |
| Table 2, contamination C(n) | `contamination` | ✓ | ✓ |
| Table 3, agreement axis | `agreement --size 2/3/4` | ✓ | ✓ |
| Table 4, the three properties of a removal | `properties` | ✓ | ✓ |
| Table 5, regeneration axis, factual and counterfactual masks | `regeneration` | second draw only | ✓ |

`bash scripts/baseline.sh` rebuilds every table and compares it byte for byte with
the frozen copy in `data/baseline/`; `md5sum -c data/baseline/MD5SUMS` checks the
frozen copies themselves.

`single_word` prints a supplementary check that is **not** a table of the paper:
each method's most and least important noun is deleted on its own and the audio is
regenerated.

### AudioGenX's masks

The AudioGenX row of Table 3 and every row of Table 5 need that method's learned
masks. The masks behind the paper's numbers were lost; the ones shipped in
`data/paper/masks/` and `data/redraw/masks/` were trained again with the authors'
own explainer (`third_party/audiogenx`). The explainer is stochastic, so they agree
with the published row at the level of a seed, not exactly — Clotho's Table 3
AudioGenX row is ρ₂ = .5650 against the published .5635. Table 3 skips the row
unless `--masks` is given:

```bash
python -m pa_t2a.utils.tables.agreement --dataset clotho --pos --masks data/paper/masks/clotho.npz
```

## Analyses added in the author response

Each changes one factor between the two axes, so that the point where the
ranking of the methods changes can be located.

| question | module | what is varied |
|---|---|---|
| Does the agreement ranking depend on the removal operator? | `operators` | the reference D(v) is rebuilt under AudioGenX's post-softmax mask and under deleting words from the string and re-encoding, for every removal of one to three words |
| Is the reversal caused by regeneration, or by the reader? | `regeneration` (ladder) | the same masks are read on the model's likelihood of the fixed sequence, under both operators, then on the model's likelihood of the regenerated audio, then by PaSST |
| Does the agreement ranking hold at the mask size AudioGenX predicts? | `predicted_size` | Table 3 with one change: for each caption the removals have the size of AudioGenX's own mask, n = round(mean(mask) · L) words, instead of 2, 3 or 4 for every caption (up to 256 removals per caption, all of them when there are fewer) |
| Is it specific to PaSST? | `regeneration` (CLAP columns) | the regenerated audio is read again with CLAP's general-purpose audio encoder |

```bash
python -m pa_t2a.utils.tables.predicted_size --dataset clotho
python -m pa_t2a.utils.tables.operators      --dataset clotho --pos
python -m pa_t2a.utils.tables.regeneration   --dataset clotho
PA_T2A_SET=redraw python -m pa_t2a.utils.tables.predicted_size --dataset test
PA_T2A_SET=redraw python -m pa_t2a.utils.tables.operators      --dataset test --pos
PA_T2A_SET=redraw python -m pa_t2a.utils.tables.regeneration   --dataset test
```

On both corpora AtMan stays ahead of AudioGenX at the size AudioGenX's own mask
predicts (ρ .636 against .564 on Clotho, .782 against .538 on the second AudioCaps
draw, under the sum; the paired bootstrap interval of the difference excludes zero
under both aggregations); AtMan stays first among the published methods under every
operator and both aggregations; AudioGenX does not overtake it while the reader
is the model's own likelihood, even on regenerated audio; it leads only once an
external audio representation reads the change, and CLAP orders all five
methods as PaSST does.

## Data

A score set is one measurement against one set of target sequences, and every set
has the same layout. `PA_T2A_SET` picks the set a table reads (`paper` by default).

```
data/
  paper/      the paper's measurements, both corpora, and the Clotho analyses of the author response
  redraw/     a complete second AudioCaps measurement on a new draw of its targets
    scores/     per-caption scores every table is built from
    targets/    the fixed target sequences Z the scores were measured against
    masks/      AudioGenX's masks, one packed file per corpus
    tokens/     every sequence Table 5 regenerated, in parts below GitHub's file limit
  baseline/   the frozen output of every table
  manifest_*.csv   caption keys and hashes (the text itself is fetched)
```

Every score is the likelihood of a fixed target sequence Z that AudioGen generated
from the caption. Clotho's targets were generated with a seed per chunk and
regenerate exactly: the shipped `data/paper/targets/clotho_sequences.pt` is
bit-identical to a fresh generation, and φ recomputed on it matches the paper's
scores to 0.0. AudioCaps' targets came from AudioGenX's `gen_audio.py`, which sets
no seed, and are lost, so `data/paper` has no AudioCaps targets, masks or Table 5;
the paper's AudioCaps scores are kept as they were measured. `data/redraw` is a
seeded regeneration of the same 1000 captions, measured through the whole pipeline
again. It reproduces the paper's AudioCaps conclusions — the ranking of all eleven
predictors in Table 3, the contamination profile in Table 2 — while individual
captions differ, because a different audio sample is being explained (per-caption φ
rankings agree at a median Spearman of 0.69 between the draws).

### What a clone does not contain

Everything the tables are built from is in the repository; nothing is linked from
outside it. Four things are fetched instead, each for a stated reason:

| what | how | why |
|---|---|---|
| caption text | `scripts/fetch.sh`, checked against `data/manifest_*.csv` hashes | the corpora's own terms (see `pa_t2a.utils.prepare.captions`); only the `content` and `ntok` rows read it |
| AtMan's reference files | `scripts/fetch.sh` | CC BY-NC-SA 4.0 cannot travel in an MIT repository; only the port check reads them |
| model weights (AudioGen, T5, PaSST, CLAP) | downloaded on first use | only needed to re-compute from the model |
| AudioSet class names | downloaded on first use from a pinned commit, checked by SHA-256 | the AudioSet ontology is CC BY-SA 4.0; only the single-word check reads them |

Because the regenerated audio of Table 5 is in the `tokens/` directories, its PaSST
and CLAP readout can be redone from a clone without generating anything (it needs
the audiocraft environment and the AudioGenX tree from "Re-computing from the
model" to decode the sequences):

```bash
PYTHONPATH=audiogenX env/audiogen/bin/python -m pa_t2a.exp.regeneration.read \
    --dataset clotho --packed data/paper/tokens --dir out/regeneration_clotho
```

## Checking the ports

```bash
bash scripts/check.sh
```

A method appears under its published name only if this passes. Four checks read
the AtMan reference; without it they report `SKIP`, and a skip is not a pass.

## Re-computing from the model

Needs a GPU, Python 3.11 and [uv](https://docs.astral.sh/uv/). Two environments,
because audiocraft pins a `transformers` that PaSST's torchvision breaks; both are
pinned to the versions the scores were measured with.

```bash
bash scripts/fetch.sh                 # captions and the AtMan reference
bash scripts/build_envs.sh            # env/audiogen and env/passt, from the two lock files
bash scripts/setup_audiogenx.sh       # AudioGenX at the paper's commit, patched; see third_party/audiogenx
PY_AUDIOGEN=env/audiogen/bin/python PY_PASST=env/passt/bin/python PY_TABLES=.venv/bin/python \
bash scripts/measure.sh clotho        # or test
```

The setup script puts the shipped targets in place, and `measure.sh` then writes to
the score set they belong to: `data/paper` for Clotho, `data/redraw` for AudioCaps. It runs every stage in dependency order — removal effects, the three
operators, the attribution methods, AudioGenX's explainer, Table 5 and the
single-word check. It takes days on one GPU; the chunk loops are independent, so
split them across machines if you have them. Every generation step is seeded, so a
re-run reproduces the same audio; AudioGenX's explainer is not, so its masks agree
with the shipped ones at the level of a seed.

To check that the whole pipeline runs before committing GPU days to it:

```bash
LIMIT=3 SET=out/smoke WORK=out/smoke_work PY_AUDIOGEN=... PY_PASST=... PY_TABLES=... \
bash scripts/measure.sh clotho
```

runs every stage on the first three captions; the removal effects and the method
scores it writes equal the shipped ones for those captions.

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

[11] Y. Wu, K. Chen, T. Zhang, Y. Hui, T. Berg-Kirkpatrick, S. Dubnov, "Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation," ICASSP 2023. Checkpoint `laion/clap-htsat-unfused`.
