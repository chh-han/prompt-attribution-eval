#!/usr/bin/env bash
# Print the tables of the paper.
# Usage: bash scripts/tables.sh [test|clotho]
set -e
cd "$(dirname "$0")/.."
DS=${1:-test}

uv run python -m pa_t2a.utils.tables.displacement                                # Table 1
uv run python -m pa_t2a.utils.tables.contamination --dataset "$DS"               # Table 2
uv run python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 2  # Table 3
uv run python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 3
uv run python -m pa_t2a.utils.tables.agreement     --dataset "$DS" --pos --size 4
uv run python -m pa_t2a.utils.tables.properties    --size 4                      # Table 4
uv run python -m pa_t2a.utils.tables.regeneration  --dataset "$DS"               # Table 5
uv run python -m pa_t2a.utils.tables.expansion     --dataset "$DS"
