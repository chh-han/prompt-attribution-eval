#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J regen-A
#SBATCH -t 0-04:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# STAGE A of the regeneration check: delete the top-phi vs bottom-phi noun
# (both single-piece, same caption) and regenerate. Skips captions already done,
# so a timeout just needs a resubmit.
#
#   DATASET=test N=50 SEEDS=5 sbatch bash/regen_validate_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/regen_validate_gen.py" \
    --picks "${PICKS:-datasets/regen_validate/picks.json}" --n "${N:-50}" --seeds "${SEEDS:-5}" \
    --outdir "${OUTDIR:-datasets/regen_validate}"
echo "DONE"
