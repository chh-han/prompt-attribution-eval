#!/usr/bin/env bash
# Fetch the two AtMan reference files that this repository does not redistribute.
#
# They are the authors' own implementation, and `tests/test_baseline_equivalence.py`
# checks our port against them numerically -- a method carries its published name
# only if that check passes. We cannot ship them: AtMan is released under
# CC BY-NC-SA 4.0, which is a NonCommercial ShareAlike licence and therefore
# incompatible with this repository's MIT terms. Fetching them yourself keeps the
# two licences separate, and `.gitignore` stops the download being committed here.
#
# By running this you obtain those files under CC BY-NC-SA 4.0 from upstream; the
# licence text is downloaded alongside them.
#
#     bash reference/fetch_atman.sh
#
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/atman"
RAW=https://raw.githubusercontent.com/Aleph-Alpha-Research/AtMan/main
mkdir -p "$DIR"
for f in atman-magma/atman_magma/manipulate_attention.py \
         atman-magma/atman_magma/conceptual_suppression.py; do
    echo "  $f"
    curl -fsSL "$RAW/$f" -o "$DIR/$(basename "$f")"
done
echo "  LICENSE-legalcode.txt"
curl -fsSL "$RAW/LICENSE-legalcode.txt" -o "$DIR/LICENSE-legalcode.txt"
cat > "$DIR/README.md" <<'EOF'
Downloaded by `reference/fetch_atman.sh` from
https://github.com/Aleph-Alpha-Research/AtMan (`atman-magma/atman_magma/`).

AtMan (Deiseroth et al., NeurIPS 2023), licensed CC BY-NC-SA 4.0 -- see
`LICENSE-legalcode.txt` here. **The MIT licence of the surrounding repository
does not apply to these files.** They are not redistributed by it; this
directory is git-ignored.

Never edit them: they are the oracle for `tests/test_baseline_equivalence.py`.
EOF
echo
echo "done -> reference/atman/"
echo "these files are CC BY-NC-SA 4.0, not MIT, and are git-ignored here."
echo "verify with: python tests/test_baseline_equivalence.py"
