# Shared header for the batch jobs. Source it; do not run it.
#
# The repository is self-locating. Everything that is NOT in the repository --
# the two GPU environments, the AudioGen checkpoint cache, the fixed EnCodec
# targets, the generated audio -- is addressed through variables with defaults,
# so a different site overrides them without editing any job script.
#
# The `#SBATCH` headers carry no account and no absolute paths, because those are
# the one thing a job script cannot take from a variable. Supply the account the
# way your site expects, e.g.
#
#     export SBATCH_ACCOUNT=your-project      # or: sbatch -A your-project ...
#
# and submit from the repository root, since the log paths are relative to it.

# SLURM copies the batch script to a spool directory, so BASH_SOURCE cannot
# locate the repository from inside a job; the caller resolves it first.
PA_TTA_REPO="${PA_TTA_REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export PA_TTA_REPO

# Python environments built by bash/build_audiogenx_env_arm.sh and
# bash/build_passt_env_arm.sh, or by uv for the CPU analysis group.
export PA_TTA_VENVS="${PA_TTA_VENVS:-$PA_TTA_REPO/env}"
# The AudioGenX tree: corpora under data/<ds>/ and explainer masks under results/.
export PA_TTA_AUDIOGENX="${PA_TTA_AUDIOGENX:-$PA_TTA_REPO/audiogenX}"
# Caches, so nothing is written to the submitting user's home directory.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PA_TTA_REPO/env/cache}"
export HF_HOME="${HF_HOME:-$PA_TTA_REPO/env/hf}"
export TORCH_HOME="${TORCH_HOME:-$PA_TTA_REPO/env/torch}"
export TMPDIR="${TMPDIR:-$PA_TTA_REPO/env/tmp}"
export PYTHONUNBUFFERED=1
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$PA_TTA_REPO/logs"
[ -f "$PA_TTA_REPO/env/hf-token" ] && export HF_TOKEN="$(cat "$PA_TTA_REPO/env/hf-token")"

py_measure () { echo "$PA_TTA_VENVS/venv-audiogenx/bin/python"; }   # AudioGen + audiocraft
py_score   () { echo "$PA_TTA_VENVS/venv-passt/bin/python"; }       # PaSST, decoupled on purpose
