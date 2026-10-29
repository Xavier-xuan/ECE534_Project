#!/bin/bash
# Start one SGLang server across all nodes of a job step, the SGLang
# counterpart of slurm/serve_vllm.sh. Run one task per node:
#   srun -N <nodes> --ntasks-per-node=1 --gpus-per-node=4 slurm/serve_sglang.sh
# Node 0 serves the API on port 8000.
#
# Only the EP strategy is chosen by us; everything else is SGLang's default
# (the cookbook's Qwen3 command only sets --tp). The EP group spans all GPUs.
# Env:
#   ATTN_TP               attention tensor-parallel size, within a node:
#                         1 = data-parallel attention, NGPU = plain TP + EP
#   RC_ROUTING_STRATEGY   unset = natural routing
#   SGLANG_EXTRA_ARGS     extra server flags (variants, profiling)
set -euo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh sglang

GPUS_PER_NODE=4
NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
NODE_RANK=${SLURM_NODEID:-0}
NGPU=$((GPUS_PER_NODE * NNODES))
HEAD=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | head -1)
ATTN_TP=${ATTN_TP:-1}

if [ -n "${RC_ROUTING_STRATEGY:-}" ]; then
  # routing_control/sglang_plugin.py replaces this switch's routing
  export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
fi

# Benchmark methodology, not tuning: no prefix (radix) cache, fixed seed.
ARGS=(
  --model-path "$MODEL"
  --tp-size "$NGPU" --ep-size "$NGPU"
  --disable-radix-cache
  --random-seed 0
  --host 0.0.0.0 --port 8000
)
if [ "$ATTN_TP" -lt "$NGPU" ]; then
  ARGS+=(--attn-dp-size $((NGPU / ATTN_TP)))
fi
# SGLang needs num_experts % ep_size == 0; 128 experts on 12 ranks get 4
# redundant slots (11 per rank), vLLM instead places 11 or 10 per rank.
if [ $((128 % NGPU)) -ne 0 ]; then
  ARGS+=(--ep-num-redundant-experts $(( (NGPU - 128 % NGPU) % NGPU )))
fi
if [ "$NNODES" -gt 1 ]; then
  ARGS+=(--nnodes "$NNODES" --node-rank "$NODE_RANK"
         --dist-init-addr "$HEAD:13345")
fi
# shellcheck disable=SC2206  # word-split on purpose; values have no spaces
ARGS+=(${SGLANG_EXTRA_ARGS:-})

exec python -m sglang.launch_server "${ARGS[@]}"
