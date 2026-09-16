#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J atman-run
#SBATCH -t 0-04:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# AtMan token scores (verified port). Runs the equivalence tests first -- the
# name is only earned if they pass.
#
#   DATASET=test LIMIT=1000 sbatch bash/atman_run_gh200.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
PY="$(py_measure)"
export PYTHONPATH="$PA_TTA_AUDIOGENX:${PYTHONPATH:-}"
cd "$PA_TTA_AUDIOGENX"

echo "=== equivalence gate ==="
# This job produces the AtMan row, so its own four checks must RUN, not skip.
# The vendored reference is CC BY-NC-SA 4.0 and is not redistributed;
# reference/fetch_atman.sh brings it in.
[ -f "$PA_TTA_REPO/reference/atman/manipulate_attention.py" ] || {
    echo "MISSING reference/atman -- run: bash reference/fetch_atman.sh"; exit 1; }
GATE="$("$PY" "$PA_TTA_REPO/tests/test_baseline_equivalence.py"; echo "rc=$?")"
echo "$GATE"
case "$GATE" in
    *"rc=0"*) ;;
    *) echo "EQUIVALENCE FAILED"; exit 1 ;;
esac
case "$GATE" in
    *SKIP*) echo "EQUIVALENCE SKIPPED -- the AtMan row is not earned"; exit 1 ;;
esac
echo
DS="${DATASET:-test}"; N="${LIMIT:-1000}"
"$PY" "$PA_TTA_REPO/scripts/atman_run.py" --dataset "$DS" --limit "$N" \
    --out "$PA_TTA_REPO/results/scores/atman_${DS}_${N}.json"
echo "EXIT=$?"
