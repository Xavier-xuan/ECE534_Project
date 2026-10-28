#!/bin/bash
# SGLang server with the same fixed config as slurm/serve_vllm.sh (single
# node), used once to pick the framework. Run on a 4-GPU node:
#   srun -N 1 --ntasks-per-node=1 --gpus-per-node=4 slurm/serve_sglang.sh
set -euo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh sglang
source $PROJ/slurm/batch_config.sh

NGPU=4
# With attention DP, SGLang divides --chunked-prefill-size and
# --max-running-requests by the DP size, so pass totals. mem-fraction-static
# raised from the default (~78K KV tokens/rank); 0.85 and 0.80 OOM at runtime
# on the gathered MoE activations, 0.77 leaves ~145K KV tokens (~94 req/rank).
exec python -m sglang.launch_server \
  --model-path "$MODEL" \
  --tp-size $NGPU --attn-dp-size $NGPU --ep-size $NGPU \
  --max-running-requests $((NGPU * MAX_NUM_SEQS)) \
  --chunked-prefill-size $((NGPU * MAX_NUM_BATCHED_TOKENS)) \
  --mem-fraction-static 0.77 \
  --context-length 4096 \
  --disable-radix-cache \
  --random-seed 0 \
  --host 0.0.0.0 --port 8000
