#!/bin/bash
# Start one SGLang server (DP-attention + EP) across all nodes of a job step,
# the SGLang counterpart of slurm/serve_vllm.sh. Run one task per node:
#   srun -N <nodes> --ntasks-per-node=1 --gpus-per-node=4 slurm/serve_sglang.sh
# Node 0 serves the API on port 8000.
#
# Fixed deployment config (same for 4/8/12/16 GPUs). Override only via env:
#   MAX_NUM_SEQS, MAX_NUM_BATCHED_TOKENS   per-DP-rank batch limits
#   RC_ROUTING_STRATEGY                    unset = natural routing
#   SGLANG_EXTRA_ARGS                      extra server flags (profiling only)
set -euo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh sglang
source $PROJ/slurm/batch_config.sh

GPUS_PER_NODE=4
NNODES=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
NODE_RANK=${SLURM_NODEID:-0}
NGPU=$((GPUS_PER_NODE * NNODES))
HEAD=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | head -1)

# Same EP-aware tuned Triton configs as vLLM (symlinks; SGLang reuses the
# up-projection config for the down projection when no _down file exists).
export SGLANG_MOE_CONFIG_DIR=$PROJ/configs/sglang_moe
if [ -n "${RC_ROUTING_STRATEGY:-}" ]; then
  # routing_control/sglang_plugin.py replaces this switch's routing
  export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
fi

# With attention DP, SGLang divides --chunked-prefill-size and
# --max-running-requests by the DP size, so pass totals. mem-fraction-static
# raised from the default (~78K KV tokens/rank); 0.85 and 0.80 OOM at runtime
# on the gathered MoE activations, 0.77 leaves ~145K KV tokens (~94 req/rank).
ARGS=(
  --model-path "$MODEL"
  --tp-size "$NGPU" --attn-dp-size "$NGPU" --ep-size "$NGPU"
  --max-running-requests $((NGPU * MAX_NUM_SEQS))
  --chunked-prefill-size $((NGPU * MAX_NUM_BATCHED_TOKENS))
  --mem-fraction-static 0.77
  --context-length 4096
  --disable-radix-cache
  --random-seed 0
  --host 0.0.0.0 --port 8000
)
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
