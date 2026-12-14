#!/usr/bin/env bash
# Print the tables of the paper, and the analyses added in the author response.
# Usage: bash scripts/tables.sh [test|clotho|redraw]
#
# test and clotho read data/paper, the paper's own measurements. AudioCaps' paper
# targets are lost, so its Table 5 and operator analysis exist only for the second
# draw in data/redraw: `bash scripts/tables.sh redraw` prints everything that set has.
set -e
cd "$(dirname "$0")/.."
DS=${1:-test}
T="python -m pa_t2a.utils.tables"

if [ "$DS" = redraw ]; then
    export PA_T2A_SET=redraw
    M=data/redraw/masks/test.npz
    $T.contamination --dataset test                                  # Table 2
    for size in 2 3 4; do
        $T.agreement --dataset test --pos --size $size --masks $M    # Table 3
    done
    $T.regeneration  --dataset test                                  # Table 5 and the ladder
    $T.operators     --dataset test --pos                            # three removal operators
    $T.predicted_size --dataset test                                 # Table 3 at AudioGenX's mask size
    $T.single_word   --dataset test                                  # supplementary, not in the paper
    $T.expansion     --dataset test
    exit 0
fi

$T.displacement                                                      # Table 1
$T.contamination --dataset "$DS"                                     # Table 2
for size in 2 3 4; do
    $T.agreement --dataset "$DS" --pos --size $size                  # Table 3
done
$T.properties    --size 4                                            # Table 4
if [ "$DS" = clotho ]; then
    $T.regeneration --dataset clotho                                 # Table 5 and the ladder
    $T.operators    --dataset clotho --pos                           # three removal operators
    $T.predicted_size --dataset clotho                               # Table 3 at AudioGenX's mask size
else
    echo "Table 5 and the author-response analyses for AudioCaps exist for the second draw only:"
    echo "    bash scripts/tables.sh redraw"
fi
$T.single_word   --dataset "$DS"                                     # supplementary, not in the paper
$T.expansion     --dataset "$DS"
