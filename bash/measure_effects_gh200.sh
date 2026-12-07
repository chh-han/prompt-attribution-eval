#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J measure
#SBATCH -t 0-04:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Per-word removal effects under one operator.
#
#   DATASET=test OPERATOR=post_softmax sbatch bash/measure_effects_gh200.sh
#   DATASET=test OPERATOR=row_deletion sbatch bash/measure_effects_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
DS="${DATASET:-test}"; N="${LIMIT:-1000}"; OP="${OPERATOR:-post_softmax}"
"$PY" "$PA_TTA_REPO/scripts/measure_effects.py" \
    --dataset "$DS" --limit "$N" --operator "$OP" ${NEIGHBOURS:+--neighbours} \
    --out "$PA_TTA_REPO/results/scores/effects_${OP}_${DS}_${N}.json"
echo "EXIT=$?"
