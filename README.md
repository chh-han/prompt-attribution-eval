# Do Evaluations of Prompt Attribution Agree with the Model's Behavior? A Study in Text-to-Audio Generation

Attribution methods get compared against each other, but there is nothing to
compare them *to*. In text-to-audio generation that reference can be computed:
AudioGen is autoregressive, so the likelihood of a fixed generated sequence is
exact, and captions are short enough to enumerate every one- and two-word
removal rather than sample it.

```
f(v)  = log p_AudioGen(Z | U_v)     Z is the sequence the original caption generated
D(v)  = f(empty) - f(v)             phi(j) = D(j),  I(j,k) = D(j,k) - D(j) - D(k)
```

`U_v` deletes the key/value rows of the removed words from cross-attention. The
reference is exact **under a stated removal operator**, not operator-independent
— measuring what that choice is worth is the point. Corpora: AudioCaps test
(1000 captions) and Clotho evaluation (1045).

## Setup

```bash
uv sync --group analysis                      # CPU, that is all the tables need
uv run python scripts/fetch_captions.py       # captions are fetched, not shipped
bash reference/fetch_atman.sh                 # AtMan oracle, CC BY-NC-SA
```

Neither fetch is bundled for licensing reasons, and both verify what they
download — see [Not included](#not-included).

## Tables

Every table rebuilds from the committed per-caption scores, on a CPU, with no
model and no classifier. `--dataset clotho` for the second corpus.

```bash
# agreement axis, both aggregation conventions; --size 3|4 scores larger removals
uv run python scripts/table_agreement.py     --dataset test --pos
# regeneration axis, both panels, seed floors
uv run python scripts/table_regeneration.py  --dataset test
# order-1/2/3 reconstruction, the Mobius check, additive R^2
uv run python scripts/table_expansion.py     --dataset test
# contamination rate at each removal size
uv run python scripts/table_contamination.py --dataset test
```

`baseline/` holds the output of these commands with `MD5SUMS`, and
`baseline/pre_refactor/` the output of the scripts that produced the published
numbers. The AudioGenX row needs that method's explainer masks, which are not
redistributed; without `--masks DIR` the row is skipped and says so.

## Scores, on a GPU

Needs AudioGen through audiocraft, the fixed EnCodec targets under
`$PA_TTA_AUDIOGENX/data/<corpus>/`, and PaSST for the regeneration axis — three
environments, because audiocraft pins one `transformers`, PaSST pulls
`timm`/`torchvision` which breaks it, and spaCy needs a third.

```bash
sbatch bash/build_audiogenx_env_arm.sh
sbatch bash/build_passt_env_arm.sh
export SBATCH_ACCOUNT=your-project     # headers carry no account; submit from the repo root
```

| stage | command |
|---|---|
| fixed targets | `bash/gen_corpus_sequences_gh200.sh` |
| phi, per-step profiles | `bash/contextcite_gh200.sh` |
| exhaustive pairs (fp32) | `DATASET=test LIMIT=1000 bash/ctxcite_pairs_gh200.sh` |
| exhaustive triples | `sbatch --array=0-7 bash/ctxcite_triples_gh200.sh` |
| sizes 4 and 5 | `bash/measure_removals_gh200.sh`, `bash/measure_size5_gh200.sh` |
| post-softmax reference point | `OPERATOR=post_softmax bash/measure_effects_gh200.sh` |
| AtMan · Chefer · Grad-CAM | `bash/{atman,chefer,gradcam}_run_gh200.sh` |
| arm A collateral motion | `bash/ctxcite_armA_gh200.sh` |
| regeneration axis | `scripts/regen_methods_pick.py`, then `bash/regen_methods{,_eval,_embed}_gh200.sh` |

fp32 is not optional for the likelihood: the fp16 floor is the same order as the
median interaction.

## Gates

A method carries its published name only if its port matches the authors' own
code, and a table is trusted only if the library still computes what the
original scripts did.

```bash
uv run python tests/test_baseline_equivalence.py   # ports vs reference/, CPU
sbatch bash/check_operator_gh200.sh                # library vs the published code path
sbatch bash/check_measure_gh200.sh                 # end-to-end vs stored scores
sbatch bash/probe_atman_gh200.sh                   # AtMan wiring on the real checkpoint
```

The GPU jobs run the first gate before anything else and abort if it fails. Two
earlier ports failed it: a post-softmax zeroing labelled "AtMan", and a
rollout-free layer sum labelled "Chefer".

## Layout

| | |
|---|---|
| `src/pa_tta/` | corpora, removal operators, the likelihood, the axes |
| `scripts/` | one stage each — measure on a GPU, aggregate on a CPU |
| `results/scores/` | the per-caption scores every table is built from |
| `baseline/` | frozen table output, so a refactor cannot move a number unnoticed |
| `gates/`, `tests/` | the equivalence checks |
| `reference/` | the original authors' implementations, the oracle for those checks |
| `bash/` | SLURM job scripts |

Stored files keep the keys they were written with — they are the evidence — and
`src/pa_tta/names.py` translates on read, raising on an unknown key. Two row
groups are not competitors: **reference points** answer phi's question under a
different removal operator, and **prompt-only baselines** read the prompt and
nothing else (not model-free: `ntok` uses the T5 tokenizer).

`results/scores/curve_*` is measured but unused by any table: contamination at
sizes one to eight on a caption set held fixed at 546 and 919.

## Not included

Model weights, the AudioGen/EnCodec checkpoints, the fixed EnCodec targets, the
AudioGenX explainer masks, the generated audio, and the corpus audio. A table
that needs a missing input says so rather than scoring a smaller sample.

Two things are fetched rather than bundled, because this repository's licence
cannot cover them:

- **Captions**, which `content` and `ntok` are computed from. What ships is
  `data/manifest_<corpus>.csv`: per index, the key identifying the row upstream
  and a SHA-256 of the caption. The join is **on the key, not on row order** —
  ours is not AudioCaps' order — and all 2,045 hashes are verified, writing
  nothing if one fails. AudioCaps is academic-use-only, Clotho's captions
  non-commercial.
- **The AtMan reference**, CC BY-NC-SA 4.0. Without it four checks report `SKIP`
  and the rest of the gate still runs — and `bash/atman_run_gh200.sh` refuses to
  produce the AtMan row while they are skipped.

The preregistrations are not included; where a script says a statistic was
preregistered, that is what it refers to.

## License

MIT (`LICENSE`) for everything in the repository. `THIRD_PARTY_NOTICES.md` gives
the terms of what `reference/` vendors and of what the two fetch steps obtain.

## Citation

Paper under submission; this section will carry the reference once it appears.
