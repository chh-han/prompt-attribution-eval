#!/usr/bin/env bash
# Rebuild every frozen table in data/baseline/ from the committed scores and compare
# it byte for byte, so a change of code cannot move a number unnoticed.
#
#   bash scripts/baseline.sh            # compare; exits non-zero on any difference
#   bash scripts/baseline.sh --write    # refresh the files and MD5SUMS
set -e
cd "$(dirname "$0")/.."
B=data/baseline
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
run () {   # run NAME [ENV=...] module args...
    local name=$1; shift
    env "$@" > "$TMP/$name"
}
M="python -m pa_t2a.utils.tables"
run displacement.txt                 $M.displacement
run properties_size4.txt             $M.properties --size 4
for ds in test clotho; do
    run contamination_$ds.txt        $M.contamination --dataset $ds
    run agreement_$ds.txt            $M.agreement --dataset $ds --pos --size 2
    run agreement_${ds}_size3.txt    $M.agreement --dataset $ds --pos --size 3
    run agreement_${ds}_size4.txt    $M.agreement --dataset $ds --pos --size 4
    run expansion_$ds.txt            $M.expansion --dataset $ds
    run single_word_$ds.txt          $M.single_word --dataset $ds
done
run regeneration_clotho.txt          $M.regeneration --dataset clotho
run operators_clotho.txt             $M.operators --dataset clotho --pos
run predicted_size_clotho.txt        $M.predicted_size --dataset clotho
R=PA_T2A_SET=redraw
K="--masks data/redraw/masks/test.npz"
run redraw_contamination_test.txt    $R $M.contamination --dataset test
run redraw_agreement_test.txt        $R $M.agreement --dataset test --pos --size 2 $K
run redraw_agreement_test_size3.txt  $R $M.agreement --dataset test --pos --size 3 $K
run redraw_agreement_test_size4.txt  $R $M.agreement --dataset test --pos --size 4 $K
run redraw_expansion_test.txt        $R $M.expansion --dataset test
run redraw_single_word_test.txt      $R $M.single_word --dataset test
run redraw_regeneration_test.txt     $R $M.regeneration --dataset test
run redraw_operators_test.txt        $R $M.operators --dataset test --pos
run redraw_predicted_size_test.txt   $R $M.predicted_size --dataset test

if [ "${1:-}" = --write ]; then
    cp "$TMP"/*.txt "$B"/
    (cd "$B" && md5sum *.txt > MD5SUMS)
    echo "wrote $(ls "$TMP" | wc -l) baselines"
    exit 0
fi
bad=0
for f in "$TMP"/*.txt; do
    name=$(basename "$f")
    if [ ! -f "$B/$name" ]; then echo "NEW      $name"; bad=1
    elif cmp -s "$f" "$B/$name"; then echo "same     $name"
    else echo "DIFFERS  $name"; diff "$B/$name" "$f" | head -20; bad=1; fi
done
exit $bad
