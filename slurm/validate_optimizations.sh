#!/bin/bash
# Validate P1/P2/EPLB on one 4-GPU node before trusting the sweeps:
#   1. per-layer timing of P1 (all EP sizes, emulated on one GPU)
#   2. per-layer timing of P2 (all P ranks emulated on one GPU)
#   3. GSM8K (200 questions, natural routing) through the server for
#      baseline, P1+P2 and EPLB
# Run inside a 1-node allocation: slurm/in_alloc.sh <jobid> slurm/validate_optimizations.sh
set -uo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh vllm
OUT=$PROJ/results/validate_optimizations
mkdir -p "$OUT"
cd "$PROJ/bench"

srun -N 1 -n 1 -w "$(hostname)" --gpus=1 --overlap \
  python check_moe_optimization.py --optimization local_glue \
  --out "$OUT/local_glue_layer.csv" > "$OUT/local_glue_layer.log" 2>&1 &
srun -N 1 -n 1 -w "$(hostname)" --gpus=1 --overlap \
  env MOE_EP_LOCAL_ACTIVATION=1 MOE_EP_LOCAL_ALIGN=1 \
  python check_hot_split.py --out "$OUT/hot_split_layer.csv" \
  > "$OUT/hot_split_layer.log" 2>&1 &
wait

gsm8k() {  # gsm8k <name> [env...]
  local name=$1; shift
  env "$@" srun -N 1 -n 1 -w "$(hostname)" --ntasks-per-node=1 --gpus-per-node=4 \
    --overlap "$PROJ/slurm/serve_vllm.sh" > "$OUT/server_$name.log" 2>&1 &
  local server=$!
  until curl -sf localhost:8000/health > /dev/null; do
    kill -0 $server 2>/dev/null || { echo "$name: server died"; return; }
    sleep 10
  done
  python "$PROJ/bench/gsm8k_check.py" --data "$PROJ/data/gsm8k/main/test-00000-of-00001.parquet" \
    -n 200 > "$OUT/gsm8k_$name.log" 2>&1
  echo "$name: $(tail -1 "$OUT/gsm8k_$name.log")"
  kill $server; wait $server 2>/dev/null
}
source "$PROJ/slurm/batch_config.sh"
export MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS
gsm8k baseline
gsm8k p1_p2 MOE_EP_LOCAL_ACTIVATION=1 MOE_EP_LOCAL_ALIGN=1 \
  MOE_EP_HOT_SPLIT=$PROJ/configs/hot_split/ngpu4_natural.json
gsm8k eplb "VLLM_EXTRA_ARGS=--enable-eplb --eplb-config {\"num_redundant_experts\":4,\"window_size\":500,\"step_interval\":500}"
