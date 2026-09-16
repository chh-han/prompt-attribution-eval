#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J ctx-tri
#SBATCH -t 0-06:00:00
#SBATCH -o logs/%x_%A_%a.log
#SBATCH -e logs/%x_%A_%a.log
#
# Exhaustive |v|=3. Strided by caption so the chunks balance (C(L,3) ~ L^3).
# Checkpoints every 10 captions, so a timeout still leaves usable data.
#
#   DATASET=test  LIMIT=1000 PAIRS=ctxpairs_test_1000_fp32.json   sbatch --array=0-7 bash/ctxcite_triples_gh200.sh
#   DATASET=clotho LIMIT=1045 PAIRS=ctxpairs_clotho_1045_fp32.json sbatch --array=0-7 bash/ctxcite_triples_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
CH="${SLURM_ARRAY_TASK_ID:-0}"
NC="${NCHUNK:-8}"
"$PY" "$PA_TTA_REPO/scripts/ctxcite_triples.py" \
    --dataset "${DATASET:-test}" --limit "${LIMIT:-1000}" --fp32 \
    --pairs "$PA_TTA_REPO/results/scores/${PAIRS:?set PAIRS}" \
    --chunk "$CH" --nchunk "$NC" \
    --out "$PA_TTA_REPO/results/scores/ctxtriples_${DATASET:-test}_c${CH}of${NC}.json"
echo "DONE"
