#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J size5
#SBATCH -t 0-04:00:00
#SBATCH -o logs/%x_%A_%a.log
#SBATCH -e logs/%x_%A_%a.log
#
# Size five on the WHOLE corpus, sampled. The by-size table is otherwise
# exhaustive; sampling is validated against it at sizes one to three.
#
#   DATASET=test sbatch --array=0-7 bash/measure_size5_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"
DS="${DATASET:-test}"; CH="${SLURM_ARRAY_TASK_ID:-0}"; NC="${NCHUNK:-8}"
"$PY" "$PA_TTA_REPO/scripts/measure_removals.py" --dataset "$DS" \
    --sizes "${SIZES:-5}" --samples "${SAMPLES:-64}" --min-words 0 \
    --chunk "$CH" --nchunk "$NC" \
    --out "$PA_TTA_REPO/results/scores/size5_${DS}_c${CH}of${NC}.json"
echo "EXIT=$?"
