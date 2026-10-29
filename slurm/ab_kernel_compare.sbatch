#!/bin/bash
# Interleaved A/B kernel timing (vLLM vs rewritten kernels) on one dedicated
# GPU, shared QoS (1 GPU, a quarter node). Expected ~5 min; limit 8 min
# (<= 1.5x, run approval rule).
#   sbatch slurm/ab_kernel_compare.sbatch
#SBATCH -A m4431_g
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -t 00:08:00
#SBATCH --gpus=1
#SBATCH -c 32
#SBATCH -J ab_kernel_compare
#SBATCH -o /pscratch/sd/x/xuanyu/moe_imbalance/results/slurm/%x_%j.out
set -uo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
source "$PROJ/env.sh" vllm
cd "$PROJ/bench"
nvidia-smi --query-gpu=name --format=csv,noheader
python ab_kernel_compare.py --cases 4:8192 16:1664 16:32768 --rounds 15
