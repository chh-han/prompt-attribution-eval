#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J loo-scheme
#SBATCH -t 0-01:30:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# A (delete the word, re-encode) vs B (drop the word's rows from the encoded K/V):
# exact leave-one-out per word, Spearman per prompt. The one measurement needed
# before the removal semantics are fixed. See scripts/loo_encoding_scheme.py.
#
#   DATASET=test LIMIT=200 sbatch bash/loo_scheme_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"

mkdir -p "$PA_TTA_REPO/results/scores"
DS="${DATASET:-test}"; N="${LIMIT:-200}"
"$PY" "$PA_TTA_REPO/scripts/loo_encoding_scheme.py" \
    --dataset "$DS" --model "${MODEL:-facebook/audiogen-medium}" --limit "$N" \
    --out "$PA_TTA_REPO/results/scores/loo_scheme_${DS}_${N}.json"
echo "DONE"
