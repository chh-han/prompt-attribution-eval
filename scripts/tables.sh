#!/usr/bin/env bash
# Print the tables of the paper.
# Usage: bash scripts/tables.sh [test|clotho]
set -e
cd "$(dirname "$0")/.."
DS=${1:-test}

python -m pa_t2a.utils.tables.displacement                                # Table 1
python -m pa_t2a.utils.tables.contamination --dataset "$DS"               # Table 2
python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 2  # Table 3
python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 3
python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 4
python -m pa_t2a.utils.tables.properties    --size 4                      # Table 4
python -m pa_t2a.utils.tables.regeneration  --dataset "$DS"               # Table 5
python -m pa_t2a.utils.tables.expansion     --dataset "$DS"
