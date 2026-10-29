#!/bin/bash
# Slowest-rank kernel analysis on one dedicated GPU (shared QoS: 1 GPU, charged
# a quarter node): vLLM, the rewritten kernels and SGLang, one after another.
#   sbatch slurm/kernel_analysis.sbatch
# Results: results/kernel_dedicated/kernel_{vllm,optimized,sglang}.csv
# Time limit: <= 1.5x the expected ~25 min (run approval rule).
#SBATCH -A m4431_g
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -t 00:37:00
#SBATCH --gpus=1
#SBATCH -c 32
#SBATCH -J kernel_analysis
#SBATCH -o /pscratch/sd/x/xuanyu/moe_imbalance/results/slurm/%x_%j.out
set -uo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
OUT=$PROJ/results/kernel_dedicated
mkdir -p "$OUT"
cd "$PROJ/bench"
CASES="4:416 4:8192 8:16384 12:24576 16:1664 16:32768"
# A dedicated GPU has no other users, so 10 calls per point are enough.
REPS=10
nvidia-smi --query-gpu=name --format=csv,noheader
echo "== $(date +%T) vllm"
(source "$PROJ/env.sh" vllm && python moe_kernel_analysis.py --cases $CASES \
  --reps $REPS --out "$OUT/kernel_vllm.csv")
echo "== $(date +%T) optimized"
(source "$PROJ/env.sh" vllm && python moe_kernel_analysis.py --cases $CASES \
  --reps $REPS --flags EP_PERSISTENT_GEMM EP_LOCAL_ACTIVATION EP_LOCAL_ALIGN \
  --out "$OUT/kernel_optimized.csv")
echo "== $(date +%T) sglang"
(source "$PROJ/env.sh" sglang && python sglang_kernel_analysis.py \
  --cases 4:416 4:8192 8:16384 16:1664 16:32768 --reps $REPS \
  --out "$OUT/kernel_sglang.csv")
echo "== $(date +%T) done"
