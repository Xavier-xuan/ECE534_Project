#!/bin/bash
# EP-aware fused_moe tuning for the local expert counts of 8/12/16 GPUs
# (E=16; E=11 and 10; E=8). M goes up to ngpu * MAX_NUM_BATCHED_TOKENS.
#SBATCH -A m4431_g
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -t 03:00:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -c 128
#SBATCH -J tune_moe
#SBATCH -o /pscratch/sd/x/xuanyu/moe_imbalance/results/slurm/%x_%j.out
set -uo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
cd $PROJ
SMALL="1 2 4 8 16 32 64 96 128 192 256 384 512 768 1024 1536 2048 3072 4096 6144 8192 12288 16384 24576 32768"
for spec in "16:49152 65536" "11:49152 65536 98304" "10:49152 65536 98304" "8:49152 65536 98304 131072"; do
  E=${spec%%:*}; BIG=${spec#*:}
  srun -N1 -n4 --gpus-per-task=1 bash -c "source env.sh vllm; python bench/tune_moe_ep.py run --local-experts $E --shard \$SLURM_PROCID --num-shards 4 --tokens $SMALL $BIG" > results/tune_moe_E$E.log 2>&1
  source env.sh vllm && python bench/tune_moe_ep.py merge --local-experts $E | tail -3
done
