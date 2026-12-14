#!/usr/bin/env bash
# Re-compute the per-caption scores from the model. Needs a GPU, the environments
# from scripts/build_envs.sh and the AudioGenX tree from scripts/setup_audiogenx.sh.
#
# Usage:
#   PY_AUDIOGEN=env/audiogen/bin/python PY_PASST=env/passt/bin/python \
#   bash scripts/measure.sh [test|clotho]
#
#   PY_AUDIOGEN   audiocraft and hear21passt (requirements-audiogenx.lock)
#   PY_PASST      PaSST alone (requirements-passt.lock)
#   PY_TABLES     the CPU environment of pyproject.toml, with spaCy's en_core_web_sm,
#                 for the single-word regeneration's picks (default: python)
#   PA_T2A_AUDIOGENX  the AudioGenX tree (default: ./audiogenX)
#
# Every stage scores the target sequences in $PA_T2A_AUDIOGENX/data/<ds>/sequences.pt
# and writes to the score set that belongs to them (see paths.py): data/paper for
# Clotho, whose shipped targets are the paper's own, and data/redraw for AudioCaps,
# whose shipped targets are the second draw. SET names another directory to write
# to. Intermediate files -- generated sequences, the explainer's output -- go to
# WORK (default ./work).
#
# LIMIT=n runs every stage on the first n captions, one chunk each, as a check that
# the pipeline runs end to end; it requires a SET of its own.
#
# Hours per stage on one GPU; the chunk loops are independent, so split them across
# machines if you have them.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
DS=${1:-test}
N=$([ "$DS" = clotho ] && echo 1045 || echo 1000)
# Eligible captions for the single-word regeneration, as preregistered.
NPICK=$([ "$DS" = clotho ] && echo 638 || echo 640)
LIMIT=${LIMIT:-}
if [ -n "$LIMIT" ] && [ -z "${SET:-}" ]; then
    echo "LIMIT=$LIMIT needs a SET of its own, so a partial run cannot overwrite the scores" >&2
    exit 1
fi
SET=${SET:-$([ "$DS" = clotho ] && echo paper || echo redraw)}
case "$SET" in paper|redraw) SETDIR=data/$SET ;; *) SETDIR=$SET ;; esac
export PA_T2A_SET=$SET
OUT=$SETDIR/scores                 # per-caption scores
MASKS=$SETDIR/masks/$DS.npz        # AudioGenX's masks, packed
TOKENS=$SETDIR/tokens              # Table 5's regenerated sequences, packed
WORK=${WORK:-work}
mkdir -p "$OUT" "$WORK"
AGX=${PA_T2A_AUDIOGENX:-$ROOT/audiogenX}
export PA_T2A_AUDIOGENX=$AGX
export PYTHONPATH="$AGX:$ROOT/src:${PYTHONPATH:-}"     # AudioGenX's audiocraft, then this package
# absolute, because the explainer runs from inside the AudioGenX tree
abs () { case $1 in /*) echo "$1" ;; */*) echo "$ROOT/$1" ;; *) echo "$1" ;; esac; }
A=$(abs "${PY_AUDIOGEN:-python}")  # AudioGen through audiocraft
P=$(abs "${PY_PASST:-python}")     # PaSST, the audio classifier
T=$(abs "${PY_TABLES:-python}")    # the CPU analysis environment

if [ -n "$LIMIT" ]; then
    RUN_N=$LIMIT; NPICK=$LIMIT; C3=1; C4=1; C5=1; COP=1; CS=1; CX=1; CG=1; CE=1
else
    RUN_N=$N; C3=8; C4=16; C5=8; COP=16; CS=32; CX=8; CG=32; CE=8
fi
LIM=(--limit "$RUN_N")

# --- targets: generated only if none are in place (setup_audiogenx.sh copies the shipped ones)
[ -f "$AGX/data/$DS/sequences.pt" ] || \
  $A -m pa_t2a.exp.groundtruth.gen_corpus_sequences --dataset "$DS" --n "$N" --chunk 8

# --- removal effects (Tables 2-4)
$A -m pa_t2a.exp.groundtruth.removal_two --dataset "$DS" "${LIM[@]}" --fp32 \
    --out "$OUT/removal_two_$DS.json"
for c in $(seq 0 $((C3 - 1))); do
  $A -m pa_t2a.exp.groundtruth.removal_three --dataset "$DS" "${LIM[@]}" --fp32 \
      --pairs "$OUT/removal_two_$DS.json" --chunk "$c" --nchunk "$C3" \
      --out "$OUT/removal_three_${DS}_c${c}of${C3}.json"
done
for c in $(seq 0 $((C4 - 1))); do
  $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --size 4 "${LIM[@]}" \
      --chunk "$c" --nchunk "$C4" --out "$OUT/removal_four_${DS}_c${c}of${C4}.json"
done
for c in $(seq 0 $((C5 - 1))); do
  $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --sizes 5 --samples 64 \
      --min-words 0 "${LIM[@]}" --chunk "$c" --nchunk "$C5" \
      --out "$OUT/removal_five_${DS}_c${c}of${C5}.json"
done
$A -m pa_t2a.exp.groundtruth.removal_effects --dataset "$DS" "${LIM[@]}" \
    --operator post_softmax --out "$OUT/loo_postsoftmax_${DS}_$N.json"
$A -m pa_t2a.exp.groundtruth.embedding_displacement --dataset "$DS" "${LIM[@]}" \
    --out "$OUT/displacement_${DS}_$N.json"

# --- the same removals under two further operators (author response)
for op in post_softmax reencode; do
  tag=${op/_/}
  for c in $(seq 0 $((COP - 1))); do
    $A -m pa_t2a.exp.groundtruth.removal_n --dataset "$DS" --sizes 1,2,3 --operator "$op" \
        "${LIM[@]}" --chunk "$c" --nchunk "$COP" --out "$OUT/removal_${tag}_${DS}_c${c}of${COP}.json"
  done
done

# --- attribution methods
$A -m pa_t2a.exp.attribution.atman_run   --dataset "$DS" "${LIM[@]}" --out "$OUT/atman_${DS}_$N.json"
$A -m pa_t2a.exp.attribution.chefer_run  --dataset "$DS" "${LIM[@]}" --out "$OUT/chefer_${DS}_$N.json"
$A -m pa_t2a.exp.attribution.gradcam_run --dataset "$DS" "${LIM[@]}" --out "$OUT/gradcam_${DS}_$N.json"

# --- AudioGenX: its explainer trains one mask per caption against conds.pt
$A -m pa_t2a.exp.attribution.build_conds --dataset "$DS" "${LIM[@]}"
CH=$(( (RUN_N + CX - 1) / CX ))
for c in $(seq 0 $((CX - 1))); do
  (cd "$AGX" && $A explain_fast.py --dataset "$DS" --start $((c * CH)) --end $(((c + 1) * CH)))
done
$A -m pa_t2a.utils.prepare.masks --src "$AGX/results/${DS}_fast" --n "$RUN_N" --out "$MASKS"

# --- Table 3's removals at the size AudioGenX's masks predict (author response)
for c in $(seq 0 $((CS - 1))); do
  $A -m pa_t2a.exp.groundtruth.removal_agx_size --dataset "$DS" ${LIMIT:+--limit "$LIMIT"} \
      --chunk "$c" --nchunk "$CS" --out "$OUT/removal_agxsize_${DS}_c${c}of${CS}.json"
done

# --- Table 5: regeneration under the factual and counterfactual masks
for c in $(seq 0 $((CG - 1))); do
  $A -m pa_t2a.exp.regeneration.generate --dataset "$DS" --masks "$MASKS" \
      ${LIMIT:+--limit "$LIMIT"} --chunk "$c" --nchunk "$CG" --outdir "$WORK/regeneration_$DS"
done
for c in $(seq 0 $((CE - 1))); do
  $A -m pa_t2a.exp.regeneration.read --dataset "$DS" --chunk "$c" --nchunk "$CE" \
      --dir "$WORK/regeneration_$DS"
done
$A -m pa_t2a.exp.regeneration.read --dataset "$DS" --merge \
    --dir "$WORK/regeneration_$DS" --out "$OUT/regeneration_$DS.json"
$A -m pa_t2a.utils.prepare.tokens --dataset "$DS" --src "$WORK/regeneration_$DS" --out "$TOKENS"

# --- supplementary: single-word regeneration (not a table of the paper)
$T -m pa_t2a.utils.prepare.single_word_picks --dataset "$DS" --n "$NPICK" --skip 0 \
    --masks "$MASKS" --out "$WORK/single_word_$DS/picks.json"
$A -m pa_t2a.exp.regeneration.single_word_gen --seeds 5 \
    --picks "$WORK/single_word_$DS/picks.json" --outdir "$WORK/single_word_$DS"
$P -m pa_t2a.exp.regeneration.single_word_eval  --dir "$WORK/single_word_$DS" \
    --out "$OUT/single_word_${DS}_passt.json"
$P -m pa_t2a.exp.regeneration.single_word_embed --dir "$WORK/single_word_$DS" \
    --out "$OUT/single_word_${DS}_embed.json"
echo "measure.sh $DS: done -> $SETDIR"
