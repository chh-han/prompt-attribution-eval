#!/usr/bin/env bash
#SBATCH -p gpu --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=8
#SBATCH -J passt-build-arm
#SBATCH -t 0-00:50:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Separate PaSST (hear21passt) venv at <repo>/env/venv-passt for AudioGenX's exact
# evaluation (Fidelity/KL). MUST be decoupled: hear21passt -> timm -> torchvision,
# and installing that into venv-arm broke MusicGen (torchvision/torch op mismatch
# + transformers import break). So the eval is a SEPARATE step: MusicGen (venv-arm)
# generates original/factual/counterfactual audio -> save wav -> PaSST (venv-passt)
# classifies -> Fidelity/KL. Key fix: torchvision from the SAME cu124 index as torch
# (pypi torchvision mismatches -> "operator torchvision::nms does not exist").
#
#   sbatch bash/build_passt_env_arm.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
V="$PA_TTA_REPO/env/venv-passt"; PY="$V/bin/python"; UV="$UV_BIN"
[ "$(uname -m)" != "aarch64" ] && { echo "ERROR: submit to gpu partition"; exit 1; }

"$UV" venv "$V" --python 3.11
# torch + torchvision + torchaudio ALL from cu124 (ops must match)
"$UV" pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
"$UV" pip install --python "$PY" timm hear21passt soundfile numpy librosa
"$UV" pip freeze --python "$PY" > "$PA_TTA_REPO/requirements-passt.lock"

echo "=== sanity ==="
"$PY" - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "torchvision", torchvision.__version__, "cuda", torch.cuda.is_available())
from hear21passt.base import get_basic_model
m = get_basic_model(mode="logits").to("cuda").eval()
with torch.no_grad():
    out = m(torch.randn(2, 32000).to("cuda"))       # 2 clips, 1s @ 32kHz
print("PaSST out", tuple(out.shape), "(expect [2, 527])", "OK")
PY
echo "=== DONE: $V ==="
