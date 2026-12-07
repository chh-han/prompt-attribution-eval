#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J ctx-size
#SBATCH -t 0-00:40:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Does f(v) keep meaning the same thing as |v| grows? Decides whether an
# exhaustive 2^L run (81% of whose subsets are mid-sized) is worth doing.
#
#   DATASET=test LIMIT=20 sbatch bash/ctxcite_subsetsize_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/ctxcite_subsetsize.py" \
    --dataset "${DATASET:-test}" --limit "${LIMIT:-20}" \
    --sizes "${SIZES:-1,2,4,8}" --samples "${SAMPLES:-8}" \
    --out "$PA_TTA_REPO/results/scores/ctxsize_${DATASET:-test}_${LIMIT:-20}_${SIZES:-1,2,4,8}.json"
echo "DONE"
