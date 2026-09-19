# An exact ground truth for prompt attribution in text-to-audio generation

Attribution methods score how much each word of a caption mattered, and those
scores get compared against each other — but there is nothing to compare them
*to*. Obtaining a ground truth would need the very interpretation the methods are
meant to supply, so evaluations use proxies instead.

Text-to-audio generation is a place where it can simply be computed. AudioGen is
autoregressive, so the likelihood of a fixed generated sequence is exact;
captions are short, so every one- and two-word removal can be enumerated rather
than sampled; and teacher forcing means nothing has to be regenerated. This
repository computes that ground truth on two corpora and uses it to measure how
much of a method's score comes from the evaluation's own design choices.

```
f(v)  = log p_AudioGen(Z | U_v)     Z is the sequence the original caption generated
D(v)  = f(empty) - f(v)             phi(j) = D(j),   I(j,k) = D(j,k) - D(j) - D(k)
```

`U_v` deletes the key/value rows of the removed words from cross-attention. The
ground truth is **exact under a stated removal operator**. It is not
operator-independent and this repository does not claim it is — measuring what
the choice of operator is worth is the point.

Corpora: AudioCaps test (1000 captions) and Clotho evaluation (1045).

## What is here

| | |
|---|---|
| `src/pa_tta/` | the library: corpora, removal operators, the likelihood, the axes |
| `scripts/` | one stage per script — measure on a GPU, aggregate on a CPU |
| `results/scores/` | the measured per-caption scores every table is built from |
| `baseline/` | frozen table output, so a refactor cannot move a number unnoticed |
| `gates/`, `tests/` | equivalence checks a method must pass to carry its published name |
| `reference/` | the original authors' implementations, the oracle for those checks |
| `bash/` | SLURM job scripts for the GPU stages |

The library never reweights or re-derives a stored score, and raises rather than
quietly computing a table on less data than it claims.

One set of scores is measured but not presented: `results/scores/curve_*` holds
contamination at sizes one to eight on a caption set held fixed at 546 and 919,
so the sizes compare like with like where the per-size table's sample shrinks.

## Rebuilding the tables — CPU, no model, no classifier

```bash
uv sync --group analysis
uv run python scripts/fetch_captions.py                        # see below
uv run python scripts/table_agreement.py     --dataset test --pos
uv run python scripts/table_regeneration.py  --dataset test
uv run python scripts/table_expansion.py     --dataset test
uv run python scripts/table_contamination.py --dataset test
```

`--dataset clotho` gives the second corpus. `--pos` adds the `content` row and
needs spaCy.

**The captions are fetched, not shipped.** `content` and `ntok` are computed from
the words, so they need the text, and that text belongs to AudioCaps and Clotho
under terms that are neither MIT nor the same as each other. What ships is
`data/manifest_<corpus>.csv`: per index, the key that identifies the row upstream
(`audiocap_id`, or the file name Clotho is indexed by) and a truncated SHA-256 of
the caption. `scripts/fetch_captions.py` downloads the two caption files, joins
**on the key rather than on row order** — our order is not AudioCaps' order, and a
positional join would misalign every row — and verifies all 2,045 hashes, writing
nothing if one fails. Everything except `content` and `ntok` runs without it. `table_agreement.py` also takes `--size 3|4` (score against
removals of exactly that many words), `--picks FILE` and `--masks DIR`.

`baseline/` holds the output of these commands, with `MD5SUMS`;
`baseline/pre_refactor/` holds the output of the scripts that produced the
published numbers, before the library existed. The two agree.

| paper content | command |
|---|---|
| agreement axis, both aggregation conventions, both samples | `table_agreement.py` |
| the three removal-operator properties (differences of that table's rows) | `table_agreement.py` |
| regeneration axis, both panels, seed floors | `table_regeneration.py` |
| the contamination rate at each removal size | `table_contamination.py` |
| order-1/2/3 reconstruction, the Möbius check, additive R² | `table_expansion.py` |

The AudioGenX row of the agreement table needs that method's explainer masks,
which are not redistributed here. Without `--masks` pointing at them the row is
skipped and says so, rather than being computed on a smaller sample.

## Regenerating the scores — GPU

Needs the AudioGen checkpoint through audiocraft, the fixed EnCodec targets under
`$PA_TTA_AUDIOGENX/data/<corpus>/`, and a PaSST environment for the regeneration
axis. Three environments, because the stacks genuinely conflict: audiocraft pins
one `transformers`, PaSST pulls `timm`/`torchvision` which breaks it, and the
spaCy checkpoint needs a third.

```bash
sbatch bash/build_audiogenx_env_arm.sh      # AudioGen + audiocraft
sbatch bash/build_passt_env_arm.sh          # PaSST, decoupled on purpose
```

| stage | command | writes |
|---|---|---|
| fixed targets for a corpus | `bash/gen_corpus_sequences_gh200.sh` | `data/<ds>/sequences.pt` |
| phi and the per-step profiles | `bash/contextcite_gh200.sh` | `ctxcite_<ds>_<n>.json` |
| exhaustive pairs, fp32 | `DATASET=test LIMIT=1000 bash/ctxcite_pairs_gh200.sh` | `ctxpairs_<ds>_<n>_fp32.json` |
| exhaustive triples, 8 chunks | `sbatch --array=0-7 bash/ctxcite_triples_gh200.sh` | `ctxtriples_<ds>_c<i>of8.json` |
| removals at sizes 4 and 5 | `bash/measure_removals_gh200.sh`, `bash/measure_size5_gh200.sh` | `size4_*`, `size5_*` |
| the post-softmax reference point | `OPERATOR=post_softmax bash/measure_effects_gh200.sh` | `eq2occl_<ds>_<n>.json` |
| AtMan, both scopes | `bash/atman_run_gh200.sh` | `atman_<ds>_<n>.json` |
| Chefer · Grad-CAM, both variants | `bash/chefer_run_gh200.sh`, `bash/gradcam_run_gh200.sh` | `chefer_*`, `gradcam_*` |
| arm A collateral motion | `bash/ctxcite_armA_gh200.sh` | `armA_<ds>_<n>.json` |
| regeneration axis: pick → generate → score | `scripts/regen_methods_pick.py`, then `bash/regen_methods{,_eval,_embed}_gh200.sh` | `picks.json`, `<idx>.pt`, `regen_methods*.json` |

`fp32 is not optional` for the likelihood: the fp16 numerical floor is the same
order as the median interaction, and `--fp32` costs about 10%.

The job scripts are self-locating and take everything outside the repository
through `PA_TTA_*` variables with defaults (`bash/env.sh`). Their `#SBATCH`
headers carry no account and no absolute paths, so supply the account the way
your site expects and submit from the repository root:

```bash
export SBATCH_ACCOUNT=your-project     # or: sbatch -A your-project bash/...
```

## Gates

A method carries its published name only if its port matches the authors' own
code, and a table is trusted only if the library still computes what the
original scripts did.

```bash
bash reference/fetch_atman.sh                      # see reference/README.md
uv run python tests/test_baseline_equivalence.py   # ports vs reference/, CPU
sbatch bash/check_operator_gh200.sh                # library vs the published code path
sbatch bash/check_measure_gh200.sh                 # end-to-end vs stored scores
sbatch bash/probe_atman_gh200.sh                   # AtMan wiring on the real checkpoint
```

The GPU job scripts run the equivalence gate before anything else and abort if it
fails. Two earlier ports failed it: a post-softmax zeroing labelled "AtMan", and
a rollout-free layer sum labelled "Chefer".

## Reading the stored files

Stored files keep the keys they were written with, because they are the evidence.
`src/pa_tta/names.py` translates on read and **raises on an unknown key** rather
than defaulting, since a silent miss would change a published number.

| label | stored key | unit | group |
|---|---|---|---|
| `phi (exact LOO)` | `d1`, `phi` | word | reference point |
| `LOO, post-softmax mask` | `eq2_occl` | word | reference point |
| `AtMan, target word only` | `atman_nc` | token | reference point |
| `AtMan, target word and its neighbours` | `atman` | token | published method |
| `AudioGenX` | `agx` | token | published method |
| `Chefer` | `chefer` | token | published method |
| `Grad-CAM-a` / `Grad-CAM-e` | `gradcam_a` / `gradcam_e` | token | published method |
| `content` | `content` | word | prompt-only baseline |
| `ntok` | `ntok` | word | prompt-only baseline |
| `random` | `random` | word | anchor, not a method |

**Reference points** are not competitors — they answer phi's question under a
different removal operator. **Prompt-only baselines** read the prompt and nothing
else; they are not model-free, since `ntok` uses the T5 tokenizer.

Three properties separate the removal operators, and each is a constructor
argument in `src/pa_tta/model/operator.py`: strength (complete deletion vs a
0.1 factor), position (before or after the softmax), and scope (the target word
only, or its neighbours too). Normalisation is not a fourth switch — before the
softmax the surviving words are renormalised, after it the mass disappears, so
position implies it.

The two axes are scored on different samples on purpose, and their numbers should
not be quoted side by side without saying which. The AudioGenX masks are soft:
`[253 × J]` floats with thousands of distinct values per caption, with their own
size per caption.

## What this repository does and does not carry

**Not here:** model weights, the AudioGen/EnCodec checkpoints, the fixed EnCodec
targets, the AudioGenX explainer masks, the generated audio of the regeneration
axis, and the corpus audio. The paths are recorded in the job scripts, and a
table that needs a missing input says so rather than quietly scoring a smaller
sample.

**Not here either:** the caption text. `scripts/fetch_captions.py` brings it
from the corpora, and what you obtain is under their terms — AudioCaps
academic-use-only, Clotho non-commercial — not under this repository's licence.
See `THIRD_PARTY_NOTICES.md`.

The preregistrations — the hypotheses and pass criteria, written before the
numbers — are not included either; they are working documents in Korean. Where a
script says a statistic was preregistered, that is what it refers to, and the
scripts label the exploratory analyses as such.

`reference/atman/` is also absent, for a licensing reason — see
`reference/README.md`.

## License

MIT (`LICENSE`), and it covers everything in the repository. The two things it
would not have covered are deliberately absent and fetched instead: the AtMan
reference implementation (`reference/fetch_atman.sh`) and the corpus captions
(`scripts/fetch_captions.py`). `THIRD_PARTY_NOTICES.md` states the terms you
accept when you run either.

## Citation

Paper under submission; this section will carry the reference once it is
published.
