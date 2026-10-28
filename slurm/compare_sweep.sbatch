#!/bin/bash
# For one GPU count, all routing strategies (timed runs only) for each
# variant, in one allocation so baselines and optimizations share nodes.
# Submit with the node count:
#   sbatch -N 4 slurm/compare_sweep.sbatch
# Optional env: VARIANTS (default "vllm local_glue hot_split eplb"), STRATEGIES,
# REPS. Results go to results/compare/<variant>/<framework>/ngpu<N>/<strategy>:
#   vllm              vLLM baseline
#   sglang            SGLang baseline
#   local_glue        vLLM + P1: MoE glue kernels touch only local rows
#                     (MOE_EP_LOCAL_ACTIVATION=1 MOE_EP_LOCAL_ALIGN=1)
#   hot_split         vLLM + P1 + P2: hot experts split over the EP group,
#                     plan from configs/hot_split/ngpu<N>_<strategy>.json
#   eplb              vLLM + its EPLB, about one redundant expert per rank
#                     (fewest >= NGPU that make 128 + R divisible by NGPU),
#                     rebalancing every 500 steps from the last 500
#SBATCH -A m4431_g
#SBATCH -C gpu&hbm40g
#SBATCH -q overrun
#SBATCH -t 08:00:00
#SBATCH --time-min=06:00:00
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH -J compare_sweep
#SBATCH -o /pscratch/sd/x/xuanyu/moe_imbalance/results/slurm/%x_%j.out
set -euo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
NNODES=${SLURM_JOB_NUM_NODES:-$(scontrol show job "$SLURM_JOB_ID" | grep -oP '\bNumNodes=\K\d+')}
NGPU=$((4 * NNODES))
REDUNDANT=$NGPU
while [ $(( (128 + REDUNDANT) % NGPU )) -ne 0 ]; do REDUNDANT=$((REDUNDANT + 1)); done

for v in ${VARIANTS:-vllm local_glue hot_split eplb}; do
  echo "##### $(date +%T) variant=$v"
  export RESULTS_ROOT=$PROJ/results/compare/$v MODES=time
  case $v in
    vllm) FRAMEWORK=vllm "$PROJ/slurm/e2e_sweep.sbatch" ;;
    sglang) FRAMEWORK=sglang "$PROJ/slurm/e2e_sweep.sbatch" ;;
    local_glue)
      FRAMEWORK=vllm MOE_EP_LOCAL_ACTIVATION=1 MOE_EP_LOCAL_ALIGN=1 \
        "$PROJ/slurm/e2e_sweep.sbatch" ;;
    hot_split)
      FRAMEWORK=vllm MOE_EP_LOCAL_ACTIVATION=1 MOE_EP_LOCAL_ALIGN=1 HOT_SPLIT=1 \
        "$PROJ/slurm/e2e_sweep.sbatch" ;;
    eplb)
      FRAMEWORK=vllm VLLM_EXTRA_ARGS="--enable-eplb --eplb-config {\"num_redundant_experts\":$REDUNDANT,\"window_size\":500,\"step_interval\":500}" \
        "$PROJ/slurm/e2e_sweep.sbatch" ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
done
