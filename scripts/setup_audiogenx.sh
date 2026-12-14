#!/usr/bin/env bash
# Set up the AudioGenX tree every GPU stage runs in: AudioGen through AudioGenX's
# fork of audiocraft, its explainer, and the fixed target sequences.
#
#   bash scripts/setup_audiogenx.sh [DEST]        # default: ./audiogenX
#
# 1. Clones AudioGenX at the commit the paper used.
# 2. Applies third_party/audiogenx/*.patch: xformers made optional (no aarch64
#    wheel; the torch attention backend is audiocraft's default), a typing fix
#    newer torch needs, and explain_fast.py -- upstream's explain.py with only the
#    caption range, the clotho corpus and the output directory changed.
# 3. Restores the audiocraft modules the AudioGenX repository does not carry
#    (data/, losses/, metrics/, grids/, ...) from audiocraft at the commit its
#    fork tracks, without overwriting anything the fork changed.
# 4. Puts each corpus's captions and shipped target sequences where the stages
#    read them. Run scripts/fetch.sh first: the captions are fetched, not shipped.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
DEST=${1:-$ROOT/audiogenX}
AGX_COMMIT=3881f1e41eb8327a6434ce955142245ad34df125
AC_COMMIT=ab95eeb

if [ ! -d "$DEST/.git" ]; then
    git clone https://github.com/hjkng/audiogenX.git "$DEST"
fi
git -C "$DEST" checkout -q "$AGX_COMMIT"
if [ ! -f "$DEST/explain_fast.py" ]; then
    git -C "$DEST" apply "$ROOT/third_party/audiogenx/transformer.patch"
    cp "$DEST/explain.py" "$DEST/explain_fast.py"
    git -C "$DEST" apply "$ROOT/third_party/audiogenx/explain_fast.patch"
fi

TMP=$(mktemp -d)
git clone -q https://github.com/facebookresearch/audiocraft.git "$TMP/repo"
mkdir -p "$TMP/out"
git -C "$TMP/repo" archive "$AC_COMMIT" audiocraft | tar -x -C "$TMP/out"
(cd "$TMP/out" && find audiocraft -type f) | while read -r f; do
    [ -e "$DEST/$f" ] || { mkdir -p "$DEST/$(dirname "$f")"; cp "$TMP/out/$f" "$DEST/$f"; }
done
rm -rf "$TMP"

for ds in test clotho; do
    mkdir -p "$DEST/data/$ds"
    [ -f "$ROOT/data/$ds.csv" ] && cp "$ROOT/data/$ds.csv" "$DEST/data/$ds/$ds.csv"
done
[ -f "$DEST/data/clotho/sequences.pt" ] || cp "$ROOT/data/paper/targets/clotho_sequences.pt" "$DEST/data/clotho/sequences.pt"
[ -f "$DEST/data/test/sequences.pt" ] || cp "$ROOT/data/redraw/targets/test_sequences.pt" "$DEST/data/test/sequences.pt"
echo "AudioGenX ready at $DEST"
echo "  Clotho targets: the paper's own. AudioCaps targets: the second draw (data/redraw);"
echo "  the paper's AudioCaps scores were measured on a first draw that was not seeded."
