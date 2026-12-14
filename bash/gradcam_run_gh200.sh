#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J gradcam
#SBATCH -t 0-04:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
echo "=== equivalence gate ==="
"$PY" "$PA_TTA_REPO/tests/test_baseline_equivalence.py" || { echo "EQUIVALENCE FAILED"; exit 1; }
echo
DS="${DATASET:-test}"; N="${LIMIT:-1000}"
if [ -n "${VERIFY:-}" ]; then
  "$PY" "$PA_TTA_REPO/scripts/gradcam_run.py" --dataset "$DS" --verify
else
  "$PY" "$PA_TTA_REPO/scripts/gradcam_run.py" --dataset "$DS" --limit "$N" \
      --out "$PA_TTA_REPO/results/scores/gradcam_${DS}_${N}.json"
fi
echo "EXIT=$?"
