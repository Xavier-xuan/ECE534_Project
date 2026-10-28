#!/bin/bash
# All routing strategies for one GPU count. Submit with the node count:
#   sbatch -N 1 slurm/e2e_sweep.sbatch      # 4 GPUs
#   sbatch -N 4 slurm/e2e_sweep.sbatch      # 16 GPUs
# Optional env: STRATEGIES, MODES (default "time stats"), REPS.
#SBATCH -A m4431_g
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH -J e2e_sweep
#SBATCH -o /pscratch/sd/x/xuanyu/moe_imbalance/results/slurm/%x_%j.out
set -euo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
source $PROJ/slurm/batch_config.sh

for s in ${STRATEGIES:-balanced natural zipf_0.5 zipf_1.0 zipf_1.5}; do
  for m in ${MODES:-time stats}; do
    echo "=== $(date +%T) strategy=$s mode=$m"
    $PROJ/bench/run_e2e.sh "$s" "$m" "${REPS:-3}" || echo "FAILED: $s $m"
  done
done
