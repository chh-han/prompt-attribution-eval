#!/usr/bin/env bash
# Fetch the two things this repository does not carry, for licensing reasons.
#
#   bash scripts/fetch.sh
#
# Captions, from AudioCaps and Clotho: the `content` and `ntok` rows are
# computed from the words. Only a key and a hash per caption are stored here, so
# the join is on the key and all 2,045 hashes are verified.
#
# The AtMan reference implementation, from its own repository: our port is
# checked against it numerically, and it is CC BY-NC-SA 4.0, which cannot travel
# inside an MIT repository.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
uv run python -m pa_tta.utils.prepare.captions "$@"
bash reference/fetch_atman.sh
