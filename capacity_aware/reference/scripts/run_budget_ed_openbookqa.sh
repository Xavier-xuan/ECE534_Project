#!/usr/bin/env bash
# Full-model EP4 OpenBookQA comparison in an existing GPU allocation.
set -euo pipefail
export METHODS="td ed ed_global ed_budget"
export SPLIT=test LIMIT=500
export BATCH_SIZE_PER_RANK="${BATCH_SIZE_PER_RANK:-64}" TIMING_REPEATS="${TIMING_REPEATS:-5}"
export GAMMAS="${GAMMAS:-1.0 2.0}" AUTO_REPORT="${AUTO_REPORT:-1}"
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_openbookqa_highload.sh"
