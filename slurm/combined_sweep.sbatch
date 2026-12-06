#!/bin/bash
# The three optimizations alone and together, natural routing, one GPU count,
# all variants in one allocation. Throughput (2 timed runs) then quality
# (GSM8K, OpenBookQA) on the same server. Submit with the node count:
#   sbatch -N 1 -t <limit> slurm/combined_sweep.sbatch      # 4 GPUs
# Optional env: VARIANTS, REPS. Results: results/combined/<variant>/vllm/ngpu<N>/natural
#   vllm       vLLM baseline
#   kernel     rewritten MoE kernels (MOE_EP_*; same flags as compare_sweep "optimized")
#   kernel_cwh kernel + cold-to-warm replication (cold_to_warm/policies/qwen3_v46.json)
#   kernel_ged_g<gamma>  kernel + GED top4_ed with capacity factor gamma
#   combined_g<gamma>    kernel + CWH + GED
# CWH and GED: routing_control/combined.py.
#SBATCH -A m4431_g
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -t 02:15:00
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH -J combined_sweep
#SBATCH -o /pscratch/sd/x/xuanyu/moe_imbalance/results/slurm/%x_%j.out
set -euo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
KERNEL="MOE_EP_LOCAL_ACTIVATION=1 MOE_EP_LOCAL_ALIGN=1 MOE_EP_PERSISTENT_GEMM=1 MOE_EP_FUSED_DECODE_ACTIVATION=1"
CWH="MOE_CWH_POLICY=$PROJ/cold_to_warm/policies/qwen3_v46.json"

"$PROJ/slurm/compile_cache.sh" restore
for v in ${VARIANTS:-vllm kernel kernel_cwh kernel_ged_g1.5 combined_g1.5 kernel_ged_g3 combined_g3}; do
  echo "##### $(date +%T) variant=$v"
  case $v in
    vllm) flags="" ;;
    kernel) flags="$KERNEL" ;;
    kernel_cwh) flags="$KERNEL $CWH" ;;
    kernel_ged_g*) flags="$KERNEL MOE_GED_GAMMA=${v#kernel_ged_g}" ;;
    combined_g*) flags="$KERNEL $CWH MOE_GED_GAMMA=${v#combined_g}" ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
  # shellcheck disable=SC2086  # flags are NAME=value words
  env $flags RESULTS_ROOT=$PROJ/results/combined/$v FRAMEWORK=vllm QUALITY=1 \
    "$PROJ/bench/run_e2e.sh" natural time "${REPS:-2}" || echo "FAILED: $v"
done
"$PROJ/slurm/compile_cache.sh" save
