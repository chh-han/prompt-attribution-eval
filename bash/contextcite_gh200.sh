#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J ctxcite
#SBATCH -t 0-02:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# ContextCite's objective ported to AudioGen: f(v) = log p(Z | U_v), EXACT
# leave-one-out over prompt words (no LASSO -- L is small enough to enumerate).
# Both ablation semantics (A re-encode / B row removal) from the same forwards,
# plus the per-step contribution profile as a byproduct.
#
#   DATASET=test LIMIT=200 sbatch bash/contextcite_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"

mkdir -p "$PA_TTA_REPO/results/scores"
DS="${DATASET:-test}"; N="${LIMIT:-200}"; A="${ARMS:-A,B}"
"$PY" "$PA_TTA_REPO/scripts/contextcite_loo.py" \
    --dataset "$DS" --model "${MODEL:-facebook/audiogen-medium}" \
    --limit "$N" --arms "$A" \
    --out "$PA_TTA_REPO/results/scores/ctxcite_${DS}_${N}.json" \
    --profiles "$PA_TTA_REPO/results/scores/ctxcite_${DS}_${N}_profiles.npz"
echo "DONE"
