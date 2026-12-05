#!/bin/bash
# Quality of one variant on a 1-node allocation (no throughput run): GSM8K
# (first 200, 256 concurrent) and OpenBookQA (500; 256 concurrent and 1).
#   slurm/in_alloc.sh <jobid> slurm/quality_check.sh <name> [NAME=value ...]
# Results: results/combined/smoke/<name>
set -uo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
source $PROJ/env.sh vllm
name=$1; shift
OUT=$PROJ/results/combined/smoke/$name; mkdir -p $OUT
env "$@" srun -N 1 -n 1 -w "$(hostname)" --ntasks-per-node=1 --gpus-per-node=4 --overlap $PROJ/slurm/serve_vllm.sh > $OUT/server.log 2>&1 &
S=$!
until curl -sf localhost:8000/health >/dev/null; do kill -0 $S 2>/dev/null || { echo "server died"; tail -50 $OUT/server.log; exit 1; }; sleep 10; done
echo "== $name"
python $PROJ/bench/gsm8k_check.py --data $PROJ/data/gsm8k/main/test-00000-of-00001.parquet -n 200 --workers 256 2>&1 | tail -1
python $PROJ/cold_to_warm/tools/evaluate_openbookqa.py --base-url http://localhost:8000 --model Qwen/Qwen3-30B-A3B --mode $name --dataset $PROJ/data/openbookqa/validation.jsonl --workers 256 --timeout 600 --output-prefix $OUT/obqa 2>&1 | tail -1 | cut -c1-120
python $PROJ/cold_to_warm/tools/evaluate_openbookqa.py --base-url http://localhost:8000 --model Qwen/Qwen3-30B-A3B --mode $name --dataset $PROJ/data/openbookqa/validation.jsonl --workers 1 --timeout 600 --output-prefix $OUT/obqa_w1 2>&1 | tail -1 | cut -c1-120
kill $S; wait $S 2>/dev/null
