#!/usr/bin/env bash
# Run on Perlmutter after selecting a real, currently available PyTorch module.
# Example: PYTORCH_MODULE=pytorch/<version> VENV_PATH="$SCRATCH/venvs/capacity-qwen3-ep4" bash scripts/setup_perlmutter.sh
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${PYTORCH_MODULE:-}" ]]; then
    if ! type module >/dev/null 2>&1; then
        printf 'The module command is unavailable. Run this from a Perlmutter login shell.\n' >&2
        exit 2
    fi
    module load "$PYTORCH_MODULE"
fi

base_python="${BASE_PYTHON:-python}"
if ! command -v "$base_python" >/dev/null 2>&1; then
    printf 'Python is unavailable. Inspect module avail pytorch and load a suitable module first.\n' >&2
    exit 2
fi

# Login nodes need not expose a GPU. Check build capabilities here; the job runs
# the real CUDA/NCCL checks under a four-GPU allocation.
"$base_python" - <<'PY'
import sys
import torch
import torch.distributed as dist
from packaging.version import Version

if sys.version_info < (3, 10):
    raise SystemExit("Python >= 3.10 is required.")
if Version(torch.__version__.split('+')[0]) < Version('2.8'):
    raise SystemExit("Select a PyTorch >= 2.8 environment before setup.")
if torch.version.cuda is None or not dist.is_nccl_available():
    raise SystemExit("The selected PyTorch must include CUDA and NCCL; CPU-only builds cannot run EP4.")
print('Base Python:', sys.executable)
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'NCCL build:', dist.is_nccl_available())
PY

venv_path="${VENV_PATH:-${SCRATCH:?Set VENV_PATH or SCRATCH}/venvs/capacity-qwen3-ep4}"
mkdir -p -- "$(dirname -- "$venv_path")"
if [[ -x "$venv_path/bin/python" && -f "$venv_path/.capacity-qwen3-pytorch-module" ]]; then
    IFS= read -r previous_module < "$venv_path/.capacity-qwen3-pytorch-module" || true
    if [[ "${previous_module:-}" != "${PYTORCH_MODULE:-}" ]]; then
        printf 'This venv records a different base module. Use the previous module or choose a fresh VENV_PATH.\n' >&2
        exit 2
    fi
fi
if [[ ! -x "$venv_path/bin/python" ]]; then
    "$base_python" -m venv --system-site-packages "$venv_path"
fi
export PYTHONNOUSERSITE=1
"$venv_path/bin/python" -m pip install -r "$project_dir/requirements.txt"
"$venv_path/bin/python" - <<'PY'
import torch
import torch.distributed as dist
import transformers
from packaging.version import Version

assert Version(torch.__version__.split('+')[0]) >= Version('2.8'), torch.__version__
assert torch.version.cuda is not None and dist.is_nccl_available(), 'CUDA/NCCL build required'
assert transformers.__version__ == '4.57.1', transformers.__version__
print('Environment ready:', torch.__version__, transformers.__version__)
PY

# Restore this module in batch jobs, since a venv may reference its libraries.
# If a pre-existing venv was created with a different base, create a fresh path.
printf '%s\n' "${PYTORCH_MODULE:-}" > "$venv_path/.capacity-qwen3-pytorch-module"
"$venv_path/bin/python" -m pip freeze > "$venv_path/capacity-qwen3-environment.txt"
printf '\nVENV_PATH=%s\n' "$venv_path"
printf 'Load the same base module before interactive use. Batch scripts restore the saved module.\n'
