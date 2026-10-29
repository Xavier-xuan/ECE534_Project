#!/bin/bash
# Start one vLLM server across all nodes of a job step. Run one task per node:
#   srun -N <nodes> --ntasks-per-node=1 --gpus-per-node=4 slurm/serve_vllm.sh
# Node 0 serves the API on port 8000; other nodes run headless engines.
#
# Only the EP strategy is chosen by us; every other serving parameter is vLLM's
# default, as in the official recipes (recipes.vllm.ai, single/multi_node_dep
# and _tep). The EP group always spans all GPUs. Env:
#   ATTN_TP     attention tensor-parallel size per DP rank, within a node:
#               1 = DEP (data-parallel attention), 4 = TEP inside each node
#   ALL2ALL     --all2all-backend (unset = vLLM's choice)
#   VLLM_MOE_ROUTING_SIMULATION_STRATEGY   unset = natural routing
#   RC_RECORD=1                            expert-load recorder (stats runs)
#   VLLM_EXTRA_ARGS                        extra serve flags (variants, profiling)
set -euo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh vllm

GPUS_PER_NODE=4
NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
NODE_RANK=${SLURM_NODEID:-0}
NGPU=$((GPUS_PER_NODE * NNODES))
HEAD=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | head -1)
ATTN_TP=${ATTN_TP:-1}
DP=$((NGPU / ATTN_TP))
DP_LOCAL=$((GPUS_PER_NODE / ATTN_TP))

# Benchmark methodology, not tuning: repeated prompts must not hit the prefix
# cache, and runs must be reproducible.
ARGS=(
  "$MODEL"
  --enable-expert-parallel
  --tensor-parallel-size "$ATTN_TP"
  --seed 0
  --no-enable-prefix-caching
)
if [ "$DP" -gt 1 ]; then
  ARGS+=(--data-parallel-size "$DP" --data-parallel-size-local "$DP_LOCAL")
  if [ "$NNODES" -gt 1 ]; then
    ARGS+=(--data-parallel-address "$HEAD" --data-parallel-rpc-port 13345)
  fi
fi
if [ -n "${ALL2ALL:-}" ]; then ARGS+=(--all2all-backend "$ALL2ALL"); fi
# shellcheck disable=SC2206  # word-split on purpose; values have no spaces
ARGS+=(${VLLM_EXTRA_ARGS:-})

export VLLM_SERVER_DEV_MODE=1   # enables /collective_rpc for the recorder
if [ "$NODE_RANK" -eq 0 ]; then
  exec vllm serve "${ARGS[@]}" --port 8000
else
  exec vllm serve "${ARGS[@]}" --headless \
    --data-parallel-start-rank $((DP_LOCAL * NODE_RANK))
fi
