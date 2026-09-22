#!/usr/bin/env bash
# Check the ports against the original authors' code, on synthetic tensors.
# A method is reported under its published name only if this passes.
#
#   bash scripts/check.sh
#
# Four of the fifteen checks read the AtMan reference; without it they report
# SKIP, and a skip is not a pass. `bash scripts/fetch.sh` brings it in.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
uv run python -m pa_t2a.checks.baseline_equivalence
