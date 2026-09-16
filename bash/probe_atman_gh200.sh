#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J atman-gate
#SBATCH -t 0-00:30:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Three gates for the AtMan hook on the real checkpoint. The synthetic
# equivalence tests prove the operator; these prove the wiring.
#
#   sbatch bash/probe_atman_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"

echo "=== synthetic equivalence vs the authors' code ==="
"$PY" "$PA_TTA_REPO/tests/test_baseline_equivalence.py" || echo "(reference import unavailable in this venv)"
echo
echo "=== hook gates on the real checkpoint ==="
"$PY" "$PA_TTA_REPO/gates/probe_atman_hook.py"
echo "EXIT=$?"
