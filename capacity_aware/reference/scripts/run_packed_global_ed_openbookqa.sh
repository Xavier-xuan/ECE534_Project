#!/usr/bin/env bash
# Use in the same one-node, four-GPU interactive allocation as previous runs.
set -euo pipefail
export METHODS="td ed_global ed_global_packed" GAMMAS=1.0
export SPLIT=test LIMIT=500 BATCH_SIZE_PER_RANK=64
export TIMING_REPEATS="${TIMING_REPEATS:-5}" WARMUP="${WARMUP:-5}"
export PROFILE_PHASES=1 PHASE_REPEATS="${PHASE_REPEATS:-3}" AUTO_REPORT=1
export RUN_SUFFIX="_packed"
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_openbookqa_highload.sh"
