#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J contam
#SBATCH -t 0-08:00:00
#SBATCH -o logs/%x_%A_%a.log
#SBATCH -e logs/%x_%A_%a.log
#
#   DATASET=test SIZE=4 sbatch --array=0-15 bash/measure_contamination_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
DS="${DATASET:-test}"; K="${SIZE:-4}"; CH="${SLURM_ARRAY_TASK_ID:-0}"; NC="${NCHUNK:-16}"
"$PY" "$PA_TTA_REPO/scripts/measure_removals.py" \
    --dataset "$DS" --size "$K" --chunk "$CH" --nchunk "$NC" \
    --out "$PA_TTA_REPO/results/scores/removals_${DS}_k${K}_c${CH}of${NC}.json"
echo "EXIT=$?"
