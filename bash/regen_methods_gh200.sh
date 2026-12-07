#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J regenM-A
#SBATCH -t 0-08:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/regen_methods_gen.py" --seeds "${SEEDS:-5}" \
    --picks "${PICKS:-datasets/regen_methods/picks.json}" \
    --outdir "${OUTDIR:-datasets/regen_methods}"
echo "EXIT=$?"
