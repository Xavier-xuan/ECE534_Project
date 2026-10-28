#!/bin/bash
# Start one vLLM server (DP-attention + EP) across all nodes of a job step.
# Run one task per node:
#   srun -N <nodes> --ntasks-per-node=1 --gpus-per-node=4 slurm/serve_vllm.sh
# Node 0 serves the API on port 8000; other nodes run headless engines.
#
# Fixed deployment config (same for 4/8/12/16 GPUs). Override only via env:
#   MAX_NUM_SEQS, MAX_NUM_BATCHED_TOKENS   per-DP-rank batch limits
#   VLLM_MOE_ROUTING_SIMULATION_STRATEGY   unset = natural routing
#   RC_RECORD=1                            expert-load recorder (stats runs)
#   VLLM_EXTRA_ARGS                        extra serve flags (profiling only)
set -euo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh vllm

GPUS_PER_NODE=4
NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
NODE_RANK=${SLURM_NODEID:-0}
NGPU=$((GPUS_PER_NODE * NNODES))
HEAD=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | head -1)

ARGS=(
  "$MODEL"
  --data-parallel-size "$NGPU"
  --data-parallel-size-local "$GPUS_PER_NODE"
  --enable-expert-parallel
  --max-num-seqs "${MAX_NUM_SEQS:?}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:?}"
  --gpu-memory-utilization 0.90
  --max-model-len 4096
  --seed 0
  --no-enable-prefix-caching
)
# shellcheck disable=SC2206  # word-split on purpose; values have no spaces
ARGS+=(${VLLM_EXTRA_ARGS:-})
if [ "$NNODES" -gt 1 ]; then
  ARGS+=(--data-parallel-address "$HEAD" --data-parallel-rpc-port 13345)
fi

export VLLM_SERVER_DEV_MODE=1   # enables /collective_rpc for the recorder
if [ "$NODE_RANK" -eq 0 ]; then
  exec vllm serve "${ARGS[@]}" --port 8000
else
  exec vllm serve "${ARGS[@]}" --headless \
    --data-parallel-start-rank $((GPUS_PER_NODE * NODE_RANK))
fi
