#!/usr/bin/env bash
# Print the tables of the paper, and the analyses added in the author response.
# Usage: bash scripts/tables.sh [test|clotho]
#
# The AudioCaps scores in data/scores were measured on the paper's targets. The
# second AudioCaps draw in data/redraw carries the analyses that need targets we
# still have; `bash scripts/tables.sh redraw` prints those (see README).
set -e
cd "$(dirname "$0")/.."
DS=${1:-test}

if [ "$DS" = redraw ]; then
    export PA_T2A_SCORES=data/redraw
    M=data/redraw/masks/test.npz
    python -m pa_t2a.utils.tables.contamination --dataset test                       # Table 2
    for size in 2 3 4; do
        python -m pa_t2a.utils.tables.agreement --dataset test --pos --size $size --masks $M  # Table 3
    done
    python -m pa_t2a.utils.tables.factual       --dataset test                       # Table 5 and the ladder
    python -m pa_t2a.utils.tables.operators     --dataset test --pos                 # three removal operators
    python -m pa_t2a.utils.tables.regeneration  --dataset test                       # supplementary
    python -m pa_t2a.utils.tables.expansion     --dataset test
    exit 0
fi

python -m pa_t2a.utils.tables.displacement                                # Table 1
python -m pa_t2a.utils.tables.contamination --dataset "$DS"               # Table 2
python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 2  # Table 3
python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 3
python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 4
python -m pa_t2a.utils.tables.properties    --size 4                      # Table 4
if [ "$DS" = clotho ]; then
    python -m pa_t2a.utils.tables.factual   --dataset clotho              # Table 5 and the ladder
    python -m pa_t2a.utils.tables.operators --dataset clotho --pos        # three removal operators
fi
python -m pa_t2a.utils.tables.regeneration  --dataset "$DS"               # supplementary, not in the paper
python -m pa_t2a.utils.tables.expansion     --dataset "$DS"
