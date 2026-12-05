#!/usr/bin/env bash
# Build the two GPU environments the measurement stages run in, pinned to the
# versions the scores were measured with.
#
#   bash scripts/build_envs.sh [DIR]          # default: ./env
#
#   DIR/audiogen   audiocraft, AudioGenX's explainer, and hear21passt for Table 5's
#                  readout (requirements-audiogenx.lock)
#   DIR/passt      PaSST alone, for the single-word regeneration's readout
#                  (requirements-passt.lock)
#
# They are separate because PaSST's torchvision breaks the transformers that
# audiocraft pins. torch comes from the CUDA 12.4 index; built and used on aarch64
# (GH200) and x86-64. Needs Python 3.11 and uv (https://docs.astral.sh/uv/).
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${1:-env}
CUDA=https://download.pytorch.org/whl/cu124

build () {   # build NAME LOCK
    local v="$DIR/$1"
    uv venv --python 3.11 "$v"
    uv pip install --python "$v/bin/python" --index-url "$CUDA" \
        torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1
    grep -vE '^(torch|torchaudio|torchvision)==' "$2" > "$v/pins.txt"
    uv pip install --python "$v/bin/python" -r "$v/pins.txt"
    uv pip install --python "$v/bin/python" --no-deps -e .
}
build audiogen requirements-audiogenx.lock
build passt    requirements-passt.lock

"$DIR/audiogen/bin/python" - <<'PY'
import torch, transformers, hear21passt
print("audiogen env: torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "| transformers", transformers.__version__)
PY
"$DIR/passt/bin/python" -c "import torch, timm, hear21passt; print('passt env: torch', torch.__version__)"
echo "PY_AUDIOGEN=$DIR/audiogen/bin/python PY_PASST=$DIR/passt/bin/python"
