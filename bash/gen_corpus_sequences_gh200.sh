#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J gen-seq
#SBATCH -t 0-02:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Build audiogenX/data/<ds>/sequences.pt -- the fixed targets Z every phi is
# scored against. See scripts/gen_corpus_sequences.py.
#
#   DATASET=clotho N=200 sbatch bash/gen_corpus_sequences_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
"$PY" "$PA_TTA_REPO/scripts/gen_corpus_sequences.py" \
    --dataset "${DATASET:-clotho}" --n "${N:-200}" --chunk "${CHUNK:-8}" --model "${MODEL:-facebook/audiogen-medium}"
echo "DONE"
