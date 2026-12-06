#!/usr/bin/env bash
# Dedicated server step for native/kernel CWH and CWH+GED.
set -euo pipefail
source "${CWH_ENV_FILE:?Set by the CWH runner}" vllm

nodes=${SLURM_STEP_NUM_NODES:-${SLURM_NNODES:-1}}
rank=${SLURM_NODEID:-0}
head="$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | sed -n '1p')"
args=("$MODEL" --enable-expert-parallel --tensor-parallel-size 1 --seed 0
      --no-enable-prefix-caching --data-parallel-size "$((4 * nodes))"
      --data-parallel-size-local 4)
if [ "$nodes" -gt 1 ]; then
  args+=(--data-parallel-address "$head" --data-parallel-rpc-port "$CWH_RPC_PORT")
fi
if [ -n "${ALL2ALL:-}" ]; then args+=(--all2all-backend "$ALL2ALL"); fi
# shellcheck disable=SC2206  # Same word splitting as the team's server launcher.
args+=(${VLLM_EXTRA_ARGS:-})
if [ -n "${MOE_CWH_CAPTURE_DIR:-}" ]; then args+=(--enforce-eager); fi

if [ "${RC_RECORD:-0}" = 1 ]; then export VLLM_SERVER_DEV_MODE=1; fi
if [ "$rank" -eq 0 ]; then
  exec vllm serve "${args[@]}" --port "$CWH_PORT"
else
  exec vllm serve "${args[@]}" --headless --data-parallel-start-rank "$((4 * rank))"
fi
