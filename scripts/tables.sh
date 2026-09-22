#!/usr/bin/env bash
# Print every table in the paper. CPU, no model, no classifier: they are rebuilt
# from the per-caption scores in data/scores/.
#
#   bash scripts/tables.sh              # AudioCaps
#   bash scripts/tables.sh clotho       # the second corpus
#
# The agreement table needs the caption text for its `content` row:
#   bash scripts/fetch.sh
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
DS="${1:-test}"

table () {                      # table <heading> <module> [args...]
    local heading="$1"; shift
    echo; echo "=== $heading"
    uv run python -m "$@"
}

table "agreement axis -- how well each method reproduces the exact pair effect" \
      pa_tta.utils.tables.agreement --dataset "$DS" --pos
for size in 3 4; do
    table "agreement axis, scored against removals of exactly $size words" \
          pa_tta.utils.tables.agreement --dataset "$DS" --pos --size "$size"
done
table "regeneration axis -- delete the named word, generate again, classify" \
      pa_tta.utils.tables.regeneration --dataset "$DS"
table "expansion -- order-1/2/3 reconstruction, the Mobius check, additive R^2" \
      pa_tta.utils.tables.expansion --dataset "$DS"
table "contamination -- how often removing part of a caption hurts more than all of it" \
      pa_tta.utils.tables.contamination --dataset "$DS"
