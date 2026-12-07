#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J regen-B
#SBATCH -t 0-01:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# STAGE B: PaSST on the Stage-A waveforms. Decoupled venv (timm/torchvision
# conflict with transformers), same posture as eval_passt_metrics.py.
#
#   sbatch bash/regen_validate_eval_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_score)"
"$PY" "$PA_TTA_REPO/scripts/regen_validate_eval.py" \
    --dir "${DIR:-datasets/regen_validate}" \
    --out "${OUT:-results/scores/regen_validate_passt.json}"
echo "DONE"
