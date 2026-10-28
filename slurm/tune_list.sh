#!/bin/bash
# Tune + merge fused_moe configs for a list of local expert counts on one
# 4-GPU node (run on that node, e.g. via slurm/in_alloc.sh <jobid>).
#   slurm/tune_list.sh 16 11      # E values; extra M sizes follow 8192*ngpu
# Resumes from saved shard files, so it can be rerun after an interruption.
set -uo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
cd $PROJ
SMALL="1 2 4 8 16 32 64 96 128 192 256 384 512 768 1024 1536 2048 3072 4096 6144 8192 12288 16384 24576 32768"
declare -A BIG=([16]="49152 65536" [11]="49152 65536 98304"
                [10]="49152 65536 98304" [8]="49152 65536 98304 131072")
for E in "$@"; do
  srun -N1 -n4 --gpus-per-task=1 bash -c "source env.sh vllm; python bench/tune_moe_ep.py run --local-experts $E --shard \$SLURM_PROCID --num-shards 4 --tokens $SMALL ${BIG[$E]}" >> results/tune_moe_E$E.log 2>&1
  (source env.sh vllm && python bench/tune_moe_ep.py merge --local-experts "$E" | tail -2)
done
