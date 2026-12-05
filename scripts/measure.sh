#!/usr/bin/env bash
# Re-compute the per-caption scores from the model. Needs a GPU and the AudioGenX
# tree from scripts/setup_audiogenx.sh.
#
# Usage:
#   PY_AUDIOGEN=/path/to/audiocraft-env/bin/python \
#   PY_PASST=/path/to/passt-env/bin/python \
#   PA_T2A_AUDIOGENX=/path/to/audiogenX \
#   bash scripts/measure.sh [test|clotho]
#
# Two environments, because PaSST's torchvision breaks the transformers audiocraft
# pins: PY_AUDIOGEN from requirements-audiogenx.lock (it carries hear21passt as well,
# which the Table 5 readout uses next to the decoder), PY_PASST with PaSST alone for
# the single-word regeneration. The picks read spaCy's en_core_web_sm.
#
# Every stage scores the target sequences in $PA_T2A_AUDIOGENX/data/<ds>/sequences.pt
# and writes to the score set that belongs to them: data/scores for Clotho, whose
# shipped targets are the paper's own, and data/redraw for AudioCaps, whose shipped
# targets are the second draw (see README). Set OUT to write elsewhere.
#
# Hours per stage on one GPU; the chunk loops are independent, so split them across
# machines if you have them.
set -e
cd "$(dirname "$0")/.."
ROOT=$PWD
DS=${1:-test}
N=$([ "$DS" = clotho ] && echo 1045 || echo 1000)
# Eligible captions for the single-word regeneration, as preregistered.
NPICK=$([ "$DS" = clotho ] && echo 638 || echo 640)
OUT=${OUT:-$([ "$DS" = clotho ] && echo data/scores || echo data/redraw)}
export PA_T2A_SCORES=$ROOT/$OUT
AGX=${PA_T2A_AUDIOGENX:-$ROOT/audiogenX}
A=${PY_AUDIOGEN:-python}          # AudioGen through audiocraft
P=${PY_PASST:-python}             # PaSST, the audio classifier
MASKS=$( [ "$OUT" = data/scores ] && echo "data/masks/$DS.npz" || echo "$OUT/masks/$DS.npz" )

# --- targets: generated only if none are in place (setup_audiogenx.sh copies the shipped ones)
[ -f "$AGX/data/$DS/sequences.pt" ] || \
  $A -m pa_t2a.exp.groundtruth.gen_corpus_sequences --dataset "$DS" --n "$N" --chunk 8

# --- removal effects (Tables 2-4)
$A -m pa_t2a.exp.groundtruth.removal_two --dataset "$DS" --limit "$N" --fp32 \
    --out "$OUT/removal_two_$DS.json"
for c in $(seq 0 7); do
  $A -m pa_t2a.exp.groundtruth.removal_three --dataset "$DS" --limit "$N" --fp32 \
      --pairs "$OUT/removal_two_$DS.json" --chunk "$c" --nchunk 8 \
      --out "$OUT/removal_three_${DS}_c${c}of8.json"
done
for c in $(seq 0 15); do
  $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --size 4 \
      --chunk "$c" --nchunk 16 --out "$OUT/removal_four_${DS}_c${c}of16.json"
done
for c in $(seq 0 7); do
  $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --sizes 5 --samples 64 \
      --min-words 0 --chunk "$c" --nchunk 8 \
      --out "$OUT/removal_five_${DS}_c${c}of8.json"
done
$A -m pa_t2a.exp.groundtruth.removal_effects --dataset "$DS" --limit "$N" \
    --operator post_softmax --out "$OUT/postsoftmax_${DS}_$N.json"
$A -m pa_t2a.exp.groundtruth.embedding_displacement --dataset "$DS" --limit "$N" \
    --out "$OUT/displacement_${DS}_$N.json"

# --- the same removals under two further operators (author response)
for op in post_softmax reencode; do
  tag=${op/_/}
  for c in $(seq 0 15); do
    $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --sizes 1,2,3 --operator "$op" \
        --chunk "$c" --nchunk 16 --out "$OUT/removal_${tag}_${DS}_c${c}of16.json"
  done
done

# --- attribution methods
$A -m pa_t2a.exp.attribution.atman_run   --dataset "$DS" --limit "$N" --out "$OUT/atman_${DS}_$N.json"
$A -m pa_t2a.exp.attribution.chefer_run  --dataset "$DS" --limit "$N" --out "$OUT/chefer_${DS}_$N.json"
$A -m pa_t2a.exp.attribution.gradcam_run --dataset "$DS" --limit "$N" --out "$OUT/gradcam_${DS}_$N.json"

# --- AudioGenX: its explainer trains one mask per caption against conds.pt
$A -m pa_t2a.exp.attribution.build_conds --dataset "$DS"
CH=$(( (N + 7) / 8 ))
for c in $(seq 0 7); do
  (cd "$AGX" && PYTHONPATH="$AGX:${PYTHONPATH:-}" \
     $A explain_fast.py --dataset "$DS" --start $((c * CH)) --end $(((c + 1) * CH)))
done
$A -m pa_t2a.utils.prepare.masks --src "$AGX/results/${DS}_fast" --n "$N" --out "$MASKS"

# --- Table 5: regeneration under the factual and counterfactual masks
for c in $(seq 0 31); do
  $A -m pa_t2a.exp.regeneration.factual_gen --dataset "$DS" --masks "$MASKS" \
      --chunk "$c" --nchunk 32 --outdir "datasets/factual_$DS"
done
for c in $(seq 0 7); do
  $A -m pa_t2a.exp.regeneration.factual_eval --dataset "$DS" --chunk "$c" --nchunk 8 \
      --dir "datasets/factual_$DS"
done
$A -m pa_t2a.exp.regeneration.factual_eval --dataset "$DS" --merge \
    --dir "datasets/factual_$DS" --out "$OUT/factual_$DS.json"
$A -m pa_t2a.utils.prepare.tokens --dataset "$DS" --src "datasets/factual_$DS" \
    --out "$( [ "$OUT" = data/scores ] && echo data/tokens || echo "$OUT/tokens" )"

# --- supplementary: single-word regeneration (not a table of the paper)
$A -m pa_t2a.utils.prepare.regen_picks --dataset "$DS" --n "$NPICK" --skip 0 \
    --masks "$MASKS" --out "datasets/regen_methods_$DS/picks.json"
$A -m pa_t2a.exp.regeneration.regen_methods_gen --seeds 5 \
    --picks "datasets/regen_methods_$DS/picks.json" --outdir "datasets/regen_methods_$DS"
$P -m pa_t2a.exp.regeneration.regen_methods_eval  --dir "datasets/regen_methods_$DS" \
    --out "$OUT/regen_methods_${DS}_passt.json"
$P -m pa_t2a.exp.regeneration.regen_methods_embed --dir "datasets/regen_methods_$DS" \
    --out "$OUT/regen_methods_${DS}_embed.json"
