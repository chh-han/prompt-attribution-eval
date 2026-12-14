#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J curve
#SBATCH -t 0-06:00:00
#SBATCH -o logs/%x_%A_%a.log
#SBATCH -e logs/%x_%A_%a.log
#
# Contamination against removal size, on a caption set held fixed across sizes.
#
#   DATASET=test sbatch --array=0-15 bash/measure_curve_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
DS="${DATASET:-test}"; CH="${SLURM_ARRAY_TASK_ID:-0}"; NC="${NCHUNK:-16}"
"$PY" "$PA_TTA_REPO/scripts/measure_removals.py" --dataset "$DS" \
    --sizes "${SIZES:-1,2,3,4,5,6,7,8}" --samples "${SAMPLES:-64}" \
    --min-words "${MINWORDS:-9}" --chunk "$CH" --nchunk "$NC" \
    --out "$PA_TTA_REPO/results/scores/curve_${DS}_c${CH}of${NC}.json"
echo "EXIT=$?"
