#!/bin/bash
# GSM8K (200 questions, natural routing) through the server for the vLLM
# baseline and all kernel changes, on one 4-GPU node. Kernel-level checks are
# separate single-GPU jobs (slurm/kernel_analysis.sbatch).
# Run inside a 1-node allocation: slurm/in_alloc.sh <jobid> slurm/validate_optimizations.sh
set -uo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh vllm
OUT=$PROJ/results/validate_optimizations
mkdir -p "$OUT"
cd "$PROJ/bench"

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
