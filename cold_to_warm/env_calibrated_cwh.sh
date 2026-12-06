# Environment for CWH variants only. The team launchers keep env.sh.
export PROJ="${CWH_PROJECT_ROOT:?Set by the CWH runner}"
export HF_HOME="$PROJ/hf_home" UV_CACHE_DIR="$PROJ/.uv_cache" UV_LINK_MODE=hardlink
export MODEL="${CWH_MODEL:-Qwen/Qwen3-30B-A3B}"
CWH_CACHE="${CWH_CACHE_DIR:-/tmp/$USER/moe_cwh_cache}"
export XDG_CACHE_HOME="$CWH_CACHE" FLASHINFER_WORKSPACE_BASE="$CWH_CACHE"
export TRITON_CACHE_DIR="$CWH_CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$CWH_CACHE/inductor"
export VLLM_CACHE_ROOT="$CWH_CACHE/vllm"
module load nccl/2.29.2-cu13 >/dev/null 2>&1
export NCCL_GRAPH_REGISTER=0
deactivate >/dev/null 2>&1 || true
source "$PROJ/envs/vllm/bin/activate"
