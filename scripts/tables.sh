#!/usr/bin/env bash
# Print the tables of the paper. CPU only: they are rebuilt from the per-caption
# removal effects in data/scores/.
#
#   bash scripts/tables.sh              # AudioCaps
#   bash scripts/tables.sh clotho       # Clotho
#
# Table 3's `content` row needs the prompt text: bash scripts/fetch.sh
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
DS="${1:-test}"

table () {                      # table <heading> <module> [args...]
    local heading="$1"; shift
    echo; echo "=== $heading"
    uv run python -m "$@"
}

table "Table 1 -- displacement of the remaining embeddings" \
      pa_t2a.utils.tables.displacement
table "Table 2 -- contaminated removals, C(n)" \
      pa_t2a.utils.tables.contamination --dataset "$DS"
for size in 2 3 4; do
    table "Table 3 -- agreement axis, removals of $size words" \
          pa_t2a.utils.tables.agreement --dataset "$DS" --pos --size "$size"
done
table "Table 4 -- what each of the three properties of a removal is worth" \
      pa_t2a.utils.tables.properties --size 4
table "Table 5 -- regeneration axis, factual and counterfactual masks" \
      pa_t2a.utils.tables.regeneration --dataset "$DS"
table "expansion -- the Mobius check behind the bound of four words" \
      pa_t2a.utils.tables.expansion --dataset "$DS"
