#!/bin/bash
# Validate the kernel changes on one 4-GPU node before trusting the sweeps:
#   1. per-layer correctness, and slowest-rank kernel timing for vLLM, the
#      rewritten kernels and SGLang (all EP sizes, emulated on one GPU each)
#   2. GSM8K (200 questions, natural routing) through the server for
#      baseline and all kernel changes (P1 + persistent GEMM)
# Run inside a 1-node allocation: slurm/in_alloc.sh <jobid> slurm/validate_optimizations.sh
set -uo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh vllm
OUT=$PROJ/results/validate_optimizations
mkdir -p "$OUT"
cd "$PROJ/bench"

# Kernel-level numbers on dedicated GPUs (the login-node GPU is shared and
# noisy): correctness, then the slowest-rank analysis for vLLM, the
# rewritten kernels and SGLang, one GPU each.
CASES="4:416 4:8192 8:16384 12:24576 16:1664 16:32768"
ONE_GPU=(srun -N 1 -n 1 -w "$(hostname)" --gpus=1 --overlap)
"${ONE_GPU[@]}" python check_moe_optimization.py --optimization all \
  --out "$OUT/all_layer.csv" > "$OUT/all_layer.log" 2>&1 &
"${ONE_GPU[@]}" python moe_kernel_analysis.py --cases $CASES \
  --out "$OUT/kernel_vllm.csv" > "$OUT/kernel_vllm.log" 2>&1 &
"${ONE_GPU[@]}" python moe_kernel_analysis.py --cases $CASES \
  --flags EP_PERSISTENT_GEMM EP_LOCAL_ACTIVATION EP_LOCAL_ALIGN \
  --out "$OUT/kernel_optimized.csv" > "$OUT/kernel_optimized.log" 2>&1 &
"${ONE_GPU[@]}" bash -c "source $PROJ/env.sh sglang && python sglang_kernel_analysis.py \
  --cases 4:416 4:8192 8:16384 16:1664 16:32768 \
  --out $OUT/kernel_sglang.csv" > "$OUT/kernel_sglang.log" 2>&1 &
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
gsm8k baseline
gsm8k optimized MOE_EP_LOCAL_ACTIVATION=1 MOE_EP_LOCAL_ALIGN=1 MOE_EP_PERSISTENT_GEMM=1
