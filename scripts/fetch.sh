#!/usr/bin/env bash
# Fetch what we do not redistribute: the prompt text, and the AtMan reference.
# Usage: bash scripts/fetch.sh
set -e
cd "$(dirname "$0")/.."

uv run python -m pa_t2a.utils.prepare.captions
bash reference/fetch_atman.sh
