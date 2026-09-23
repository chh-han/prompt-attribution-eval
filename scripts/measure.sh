#!/usr/bin/env bash
# Re-compute data/scores/ from the model. Needs a GPU, and two environments that
# cannot be one: audiocraft pins a transformers that PaSST's torchvision breaks.
#
# Usage:
#   PY_AUDIOGEN=/path/to/audiocraft-env/bin/python \
#   PY_PASST=/path/to/passt-env/bin/python \
#   PA_T2A_AUDIOGENX=/path/to/audiogenX \
#   bash scripts/measure.sh [test|clotho]
#
# Hours per stage on one GPU; run the chunk loops in parallel if you have more.
set -e
cd "$(dirname "$0")/.."
DS=${1:-test}
N=$([ "$DS" = clotho ] && echo 1045 || echo 1000)
# Eligible captions for the regeneration axis, as preregistered: the picker
# defaults are the smoke-scale run (150 captions after skipping 100) and would
# quietly build the axis from a different sample than the one published.
NPICK=$([ "$DS" = clotho ] && echo 638 || echo 640)
A=${PY_AUDIOGEN:-python}          # AudioGen through audiocraft
P=${PY_PASST:-python}             # PaSST, the audio classifier

$A -m pa_t2a.exp.groundtruth.gen_corpus_sequences --dataset "$DS" --n "$N" --chunk 8
$A -m pa_t2a.exp.groundtruth.removal_two --dataset "$DS" --limit "$N" --fp32 \
    --out "data/scores/removal_two_$DS.json"
for c in $(seq 0 7); do
  $A -m pa_t2a.exp.groundtruth.removal_three --dataset "$DS" --limit "$N" --fp32 \
      --pairs "data/scores/removal_two_$DS.json" --chunk "$c" --nchunk 8 \
      --out "data/scores/removal_three_${DS}_c${c}of8.json"
done
for c in $(seq 0 15); do
  $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --size 4 \
      --chunk "$c" --nchunk 16 --out "data/scores/removal_four_${DS}_c${c}of16.json"
done
for c in $(seq 0 7); do
  $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --sizes 5 --samples 64 \
      --min-words 0 --chunk "$c" --nchunk 8 \
      --out "data/scores/removal_five_${DS}_c${c}of8.json"
done
$A -m pa_t2a.exp.groundtruth.removal_effects --dataset "$DS" --limit "$N" \
    --operator post_softmax --out "data/scores/postsoftmax_${DS}_$N.json"
$A -m pa_t2a.exp.groundtruth.embedding_displacement --dataset "$DS" --limit "$N" \
    --out "data/scores/displacement_${DS}_$N.json"

$A -m pa_t2a.exp.attribution.atman_run   --dataset "$DS" --limit "$N" --out "data/scores/atman_${DS}_$N.json"
$A -m pa_t2a.exp.attribution.chefer_run  --dataset "$DS" --limit "$N" --out "data/scores/chefer_${DS}_$N.json"
$A -m pa_t2a.exp.attribution.gradcam_run --dataset "$DS" --limit "$N" --out "data/scores/gradcam_${DS}_$N.json"

$A -m pa_t2a.utils.prepare.regen_picks --dataset "$DS" --n "$NPICK" --skip 0 \
    --out "datasets/regen_methods_$DS/picks.json"
$A -m pa_t2a.exp.regeneration.regen_methods_gen --seeds 5 \
    --picks "datasets/regen_methods_$DS/picks.json" --outdir "datasets/regen_methods_$DS"
$P -m pa_t2a.exp.regeneration.regen_methods_eval  --dir "datasets/regen_methods_$DS" \
    --out "data/scores/regen_methods_${DS}_passt.json"
$P -m pa_t2a.exp.regeneration.regen_methods_embed --dir "datasets/regen_methods_$DS" \
    --out "data/scores/regen_methods_${DS}_embed.json"
