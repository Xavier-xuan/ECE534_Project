#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
module load "${PYTORCH_MODULE:-pytorch/2.8.0}"
export VLLM_ENV="${VLLM_ENV:-$SCRATCH/venvs/obqa-engines/vllm-0.11.0}"
export MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-$SCRATCH/hf-capacity-qwen3/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39}"
export PYTHONPATH="$PWD/runtime:$PWD/../reference" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_PLUGINS=qwen_global_drop VLLM_USE_FLASHINFER_MOE_FP16=0
exec "$VLLM_ENV/bin/python" "$PWD/scripts/sweep.py" "$@"
