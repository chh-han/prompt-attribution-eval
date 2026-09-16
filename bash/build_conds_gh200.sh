#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J conds
#SBATCH -t 0-02:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Build audiogenX/data/<ds>/sequences.pt -- the fixed targets Z every phi is
# scored against. See scripts/build_conds.py.
#
#   DATASET=clotho N=200 sbatch bash/gen_corpus_sequences_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/build_conds.py" \
    --dataset "${DATASET:-clotho}" ${VERIFY:+--verify} ${LIMIT:+--limit $LIMIT}
echo "DONE"
