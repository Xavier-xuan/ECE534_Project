# Common environment for the moe_imbalance project. Usage: source env.sh [vllm|sglang]
export PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
export HF_HOME=$PROJ/hf_home
export UV_CACHE_DIR=$PROJ/.uv_cache
export UV_LINK_MODE=hardlink
export MODEL=Qwen/Qwen3-30B-A3B
# Compile/JIT caches go to node-local /tmp (RAM-backed on compute nodes):
# $HOME does not support flock there (errno 524), and on pscratch (Lustre)
# small-file writes make torch.compile + Triton take 10+ minutes. /tmp lives
# for the whole job, so only the first server start in a job compiles.
CACHE=/tmp/$USER/moe_cache
export XDG_CACHE_HOME=$CACHE
export FLASHINFER_WORKSPACE_BASE=$CACHE
export TRITON_CACHE_DIR=$CACHE/triton
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export VLLM_CACHE_ROOT=$CACHE/vllm
export SGLANG_CACHE_DIR=$CACHE/sglang
export SGLANG_JIT_CACHE_DIR=$CACHE/sglang/jit
export TVM_FFI_CACHE_DIR=$CACHE/tvm-ffi
export SGLANG_BUILD_RUST_EXTS=none
# EP-aware tuned fused_moe configs (bench/tune_moe_ep.py); point this at an
# empty directory to get vLLM's default configs instead.
export VLLM_TUNED_CONFIG_FOLDER=${VLLM_TUNED_CONFIG_FOLDER:-$PROJ/configs/fused_moe}
# NCCL with the AWS OFI (libfabric) plugin for Slingshot
module load nccl/2.29.2-cu13 >/dev/null 2>&1
# Multi-node CUDA-graph capture fails with NCCL buffer registration ("unhandled
# cuda error"); off everywhere so 4-GPU runs match (no difference measured).
export NCCL_GRAPH_REGISTER=0
deactivate >/dev/null 2>&1 || true
if [ -n "$1" ]; then source $PROJ/envs/$1/bin/activate; fi
