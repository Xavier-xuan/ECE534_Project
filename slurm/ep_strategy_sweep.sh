#!/bin/bash
# Pick the EP strategy: one timed run (natural routing, 200 prompts per GPU)
# per candidate, all other serving parameters at the frameworks' defaults.
# Run inside an allocation (1 node = 4 GPUs, 4 nodes = 16 GPUs):
#   slurm/in_alloc.sh <jobid> slurm/ep_strategy_sweep.sh
# Results: results/ep_strategy/<candidate>/<framework>/ngpu<N>/natural/run1.json
#
# Candidates are framework:name:ATTN_TP[:ALL2ALL]. The EP group always spans
# all GPUs; ATTN_TP is the attention tensor-parallel size inside a node
# (1 = DEP, 4 = TEP per node, DP across nodes). Cross-node TEP (attention TP
# over Slingshot with 4 KV heads) and DeepEP/pplx (Hopper, InfiniBand) are not
# candidates on this machine.
set -uo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
NNODES=${SLURM_JOB_NUM_NODES:-$(scontrol show job "$SLURM_JOB_ID" | grep -oP '\bNumNodes=\K\d+')}
if [ "$NNODES" -eq 1 ]; then
  DEFAULT="vllm:dep:1 vllm:dep_naive:1:naive vllm:dp2_tp2:2 vllm:tep:4 sglang:dep:1 sglang:tep:4"
else
  DEFAULT="vllm:dep:1 vllm:dp_tp4:4 sglang:dep:1 sglang:dp_tp4:4"
fi
for c in ${CANDIDATES:-$DEFAULT}; do
  IFS=: read -r framework name attn_tp all2all <<< "$c"
  echo "=== $(date +%T) $framework $name ATTN_TP=$attn_tp ALL2ALL=${all2all:-default}"
  FRAMEWORK=$framework ATTN_TP=$attn_tp ALL2ALL=${all2all:-} \
    RESULTS_ROOT=$PROJ/results/ep_strategy/$name \
    "$PROJ/bench/run_e2e.sh" natural time 1 || echo "FAILED: $c"
done
for c in ${CANDIDATES:-$DEFAULT}; do
  IFS=: read -r framework name _ <<< "$c"
  printf "%-7s %-9s " "$framework" "$name"
  "$PROJ/envs/vllm/bin/python" "$PROJ/bench/summarize.py" \
    --root "$PROJ/results/ep_strategy/$name/$framework" | tail -n +2
done
