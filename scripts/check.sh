#!/usr/bin/env bash
# Check our ports against the authors' own code, on synthetic tensors.
# Usage: bash scripts/check.sh
set -e
cd "$(dirname "$0")/.."

python -m pa_t2a.checks.baseline_equivalence
