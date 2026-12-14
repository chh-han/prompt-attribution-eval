#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J op-equiv
#SBATCH -t 0-01:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
#   DATASET=test LIMIT=10 sbatch bash/check_operator_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/gates/check_operator_equivalence.py" \
    --dataset "${DATASET:-test}" --limit "${LIMIT:-10}"
echo "EXIT=$?"
