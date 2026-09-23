#!/usr/bin/env bash
# Check our ports against the authors' own code, on synthetic tensors.
# Usage: bash scripts/check.sh
set -e
cd "$(dirname "$0")/.."

uv run python -m pa_t2a.checks.baseline_equivalence
