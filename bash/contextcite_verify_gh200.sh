#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J ctx-verify
#SBATCH -t 0-00:40:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Invariants for the ContextCite port: sign anchors + "does the ablation reach
# the model at all". See scripts/contextcite_verify.py.
#
#   DATASET=test LIMIT=20 sbatch bash/contextcite_verify_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/contextcite_verify.py" \
    --dataset "${DATASET:-test}" --limit "${LIMIT:-20}"
echo "EXIT=$?"
