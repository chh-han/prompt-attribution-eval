#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J meas-equiv
#SBATCH -t 0-01:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
DS="${DATASET:-test}"; N="${LIMIT:-8}"
"$PY" "$PA_TTA_REPO/scripts/measure_effects.py" --dataset "$DS" --limit "$N" \
    --operator post_softmax --out "/tmp/measure_post_softmax_${DS}.json"
"$PY" "$PA_TTA_REPO/gates/check_measure_matches_stored.py" "$DS" "$N"
echo "EXIT=$?"
