#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J ctx-armA
#SBATCH -t 0-01:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# How much of the encoder output does arm A move that arm B leaves alone?
#
#   DATASET=test LIMIT=1000 sbatch bash/ctxcite_armA_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/ctxcite_armA_collateral.py" \
    --dataset "${DATASET:-test}" --limit "${LIMIT:-1000}" \
    --out "$PA_TTA_REPO/results/scores/armA_${DATASET:-test}_${LIMIT:-1000}.json"
echo "DONE"
