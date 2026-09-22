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

Needs AudioGen through audiocraft and the fixed EnCodec targets under
`$PA_TTA_AUDIOGENX/data/<corpus>/`. Two environments, because audiocraft pins
one `transformers` and PaSST pulls `timm`/`torchvision` which breaks it: build
one from `requirements-audiogenx.lock`, and one with PaSST for the stages marked
below. Every stage below is one command; each script's docstring repeats it.

```bash
# fixed targets Z, once per corpus
python scripts/gen_corpus_sequences.py --dataset clotho --n 1045 --chunk 8
# phi and the per-step profiles
python scripts/contextcite_loo.py --dataset test --limit 200     --out results/scores/ctxcite_test_200.json
# exhaustive pairs -- fp32 is not optional, the fp16 floor is the same order as
# the median interaction
python scripts/ctxcite_pairs.py --dataset test --limit 1000 --fp32     --out results/scores/ctxpairs_test_1000_fp32.json
# exhaustive triples, in chunks: --chunk 0..7
python scripts/ctxcite_triples.py --dataset test --limit 1000 --fp32     --pairs results/scores/ctxpairs_test_1000_fp32.json --chunk 0 --nchunk 8     --out results/scores/ctxtriples_test_c0of8.json
# size four exhaustively, in chunks: --chunk 0..15
python scripts/measure_removals.py --dataset test --size 4 --chunk 0 --nchunk 16     --out results/scores/removals_test_k4_c0of16.json
# size five, sampled at 64 subsets per caption
python scripts/measure_removals.py --dataset test --sizes 5 --samples 64     --min-words 0 --chunk 0 --nchunk 16     --out results/scores/size5_test_c0of16.json
# the post-softmax reference point
python scripts/measure_effects.py --dataset test --limit 1000     --operator post_softmax --out results/scores/eq2occl_test_1000.json
# the three methods; --verify runs their shape checks first
python scripts/atman_run.py   --dataset test --limit 1000 --out results/scores/atman_test_1000.json
python scripts/chefer_run.py  --dataset test --limit 1000 --out results/scores/chefer_test_1000.json
python scripts/gradcam_run.py --dataset test --limit 1000 --out results/scores/gradcam_test_1000.json
# what re-encoding moves in the words that were NOT removed
python scripts/ctxcite_armA_collateral.py --dataset test --limit 1000     --out results/scores/armA_test_1000.json
# regeneration axis: pick, generate, then score in the PaSST environment
python scripts/regen_methods_pick.py --dataset test
python scripts/regen_methods_gen.py --seeds 5     --picks datasets/regen_methods/picks.json --outdir datasets/regen_methods
python scripts/regen_methods_eval.py  --dir datasets/regen_methods --out results/scores/regen_methods_passt.json
python scripts/regen_methods_embed.py --dir datasets/regen_methods --out results/scores/regen_methods_embed.json
```

The SLURM wrappers these were run under are not in the repository: a partition,
a time limit and a chunk count are one cluster's, and the commands above are
what they executed.

## Gates

A method carries its published name only if its port matches the authors' own
code, and a table is trusted only if the library still computes what the
original scripts did.

```bash
# ports vs reference/, CPU, no model
uv run python tests/test_baseline_equivalence.py
# the library vs the code path that produced the published numbers  [GPU]
python gates/check_operator_equivalence.py --dataset test --limit 10
# end-to-end vs the stored scores                                   [GPU]
python scripts/measure_effects.py --dataset test --limit 20 --operator post_softmax     --out /tmp/measure_post_softmax_test.json
python gates/check_measure_matches_stored.py test 20
# AtMan's wiring on the real checkpoint                             [GPU]
python gates/probe_atman_hook.py
```

The first gate is why the measurement scripts do not import the library: they
are the independent code path it is checked against. Two earlier ports failed
it — a post-softmax zeroing labelled "AtMan", and a rollout-free layer sum
labelled "Chefer".

## Layout

| | |
|---|---|
| `src/pa_tta/` | the library: corpora, removal operators, the likelihood, the axes. No entry points |
| `scripts/` | the entry points, one stage each. The four `table_*.py` are thin CLIs over the library; the measurement scripts deliberately are not (see Gates) |
| `results/scores/` | the per-caption scores every table is built from |
| `baseline/` | frozen table output, so a refactor cannot move a number unnoticed |
| `gates/`, `tests/` | the equivalence checks |
| `reference/` | the original authors' implementations, the oracle for those checks |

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
  and the rest of the gate still runs. A skip is not a pass: the AtMan row is
  not earned until those four have run against the real files.

The preregistrations are not included; where a script says a statistic was
preregistered, that is what it refers to.

## License

MIT (`LICENSE`) for everything in the repository. `THIRD_PARTY_NOTICES.md` gives
the terms of what `reference/` vendors and of what the two fetch steps obtain.

## Citation

Paper under submission; this section will carry the reference once it appears.
