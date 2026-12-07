#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=16
#SBATCH -J agx-build-arm
#SBATCH -t 0-03:00:00
#SBATCH -o logs/%x_%j.log
#SBATCH -e logs/%x_%j.log
#
# Build the AudioGenX-reproduction venv at <repo>/env/venv-audiogenx (aarch64 GH200)
# to run AudioGenX EXACTLY as the paper: AudioGen model + their AudioCaps val/test
# captions + their PaSST Fid/KL eval. Validates that we reproduce Table 1 BEFORE any
# MusicGen work. Uses the repo's LOCAL audiocraft (audiogenX/audiocraft, their fork).
#
# Two upstream deps do NOT build on aarch64 and are DROPPED (neither is needed for the
# AudioGen text->audio explain/eval path):
#   - demucs  -> pulls `sphn` -> Rust `audiopus_sys` needs a system opus lib + cmake
#               (build failed). demucs is only used by the MusicGen melody/chroma stem
#               conditioner (conditioners.py, lazy import), never by AudioGen.
#   - xformers-> no aarch64 wheel, source build fails. The transformer default backend
#               is 'torch'; audiogenX/audiocraft/modules/transformer.py is PATCHED to
#               guard the xformers imports (ops.unbind -> torch, LowerTriangularMask).
# Installs are STAGED so a failure localizes (the old single atomic install hid it).
#
#   sbatch bash/build_audiogenx_env_arm.sh
set -uo pipefail
PA_TTA_REPO="${PA_TTA_REPO:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$PA_TTA_REPO/bash/env.sh"
export VENV_DIR="$PA_TTA_REPO/env/venv-audiogenx"
UV="$UV_BIN"; PY="$VENV_DIR/bin/python"
echo "arch=$(uname -m) (must be aarch64)  VENV=$VENV_DIR"
[ "$(uname -m)" != "aarch64" ] && { echo "ERROR: submit to gpu partition"; exit 1; }

stage() { echo; echo "=== STAGE: $1 ==="; shift; "$UV" pip install --python "$PY" "$@" || { echo "STAGE FAILED: $*"; exit 1; }; }

rm -rf "$VENV_DIR"
"$UV" venv "$VENV_DIR" --python 3.11
"$UV" pip install --python "$PY" wheel setuptools

# torch stack (GH200 aarch64 cu124, known-good) — torch + torchaudio + torchvision
# ALL from the SAME cu124 index (hear21passt/timm need torchvision; ops must match).
stage "torch cu124" --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1

# Stage 1 — audiocraft core + EnCodec/transformers + explain.py deps (pandas!).
stage "audiocraft core" \
  "numpy<2" pandas einops omegaconf "hydra-core>=1.1" hydra_colorlog julius num2words \
  sentencepiece "transformers==4.37.1" huggingface_hub tqdm librosa torchmetrics \
  encodec protobuf av

# Stage 2 — audiocraft training utils + spacy text tokenizer (import spacy is top-level).
stage "audiocraft utils + spacy" "spacy==3.5.2" flashy dora-search

# Stage 3 — PaSST classifier for the Fid/KL eval.
stage "hear21passt" timm hear21passt

# Best-effort: the WhiteSpaceTokenizer path calls spacy.load("en_core_web_sm").
# AudioGen uses a T5 conditioner (no spacy model), so this is insurance only.
"$PY" -m spacy download en_core_web_sm || echo "WARN: en_core_web_sm not downloaded (AudioGen shouldn't need it)"

echo; echo "=== sanity: import the exact reproduction path ==="
"$PY" - <<'PY'
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())
import os, sys; sys.path.insert(0, os.environ["PA_TTA_AUDIOGENX"])
from audiocraft.models import AudioGen, Explainer, MaskGenerator
print("local audiocraft import OK (AudioGen/Explainer/MaskGenerator) — xformers-free")
from hear21passt.base import get_basic_model
m = get_basic_model(mode="logits").eval()
print("hear21passt import OK")
import pandas, julius
print("pandas/julius OK")
print("SANITY PASS")
PY
"$UV" pip freeze --python "$PY" > "$PA_TTA_REPO/requirements-audiogenx.lock"
echo "=== DONE: $VENV_DIR ==="
