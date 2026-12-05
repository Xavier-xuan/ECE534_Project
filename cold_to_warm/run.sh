#!/usr/bin/env bash
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Match the original experiment and keep parent-shell experiment flags out.
while IFS= read -r name; do
    case "$name" in
        CWH_SAFE_DEADLINE|CWH_IMAGE|CWH_BENCH_NODE) ;;
        CWH_*|VLLM_*|PYTHONHOME|TVM_FFI_DISABLE_TORCH_C_DLPACK) unset "$name" ;;
    esac
done < <(compgen -e)
export PYTHONPATH="$root"
export VLLM_PLUGINS=cwh_v4 VLLM_USE_V1=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
exec python3 "$root/tools/compare.py" "$@"
