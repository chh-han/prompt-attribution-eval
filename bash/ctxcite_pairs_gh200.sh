#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J ctx-pairs
#SBATCH -t 0-08:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Exhaustive |v|<=2: exact LOO + exact pairwise interactions I(j,k).
# Checkpoints every 20 captions, so a timeout still leaves usable data.
#
#   DATASET=test LIMIT=200 sbatch bash/ctxcite_pairs_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/ctxcite_pairs.py" \
    --dataset "${DATASET:-test}" --limit "${LIMIT:-200}" \
    --max-words "${MAXW:-0}" ${FP32:+--fp32} \
    --out "$PA_TTA_REPO/results/scores/ctxpairs_${DATASET:-test}_${LIMIT:-200}${FP32:+_fp32}.json"
echo "DONE"
