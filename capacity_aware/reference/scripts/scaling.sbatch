#!/bin/bash -l
# Resource requests are supplied by scripts/submit_scaling.py.
set -euo pipefail
cd -- "${PROJECT_DIR:-$PWD}"
: "${SCALING_NODES:?}" "${GPUS_PER_NODE:?}" "${VENV_PATH:?}"
[[ "${SLURM_JOB_NUM_NODES:?}" == "$SCALING_NODES" ]] || { echo 'Node allocation mismatch' >&2; exit 2; }
[[ "${SLURM_NTASKS:?}" == "$SCALING_NODES" ]] || { echo 'Require one Slurm task per node' >&2; exit 2; }
if [[ -z "${PYTORCH_MODULE:-}" && -f "$VENV_PATH/.capacity-qwen3-pytorch-module" ]]; then
    IFS= read -r PYTORCH_MODULE < "$VENV_PATH/.capacity-qwen3-pytorch-module" || true
fi
export PYTORCH_MODULE="${PYTORCH_MODULE:-pytorch/2.8.0}"
module load "$PYTORCH_MODULE"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
py="$VENV_PATH/bin/python"
[[ -x "$py" ]] || { echo 'Missing Linux VENV_PATH/bin/python' >&2; exit 2; }
world=$((SCALING_NODES * GPUS_PER_NODE))
((world <= 32 && 128 % world == 0)) || { echo 'Expected EP degree dividing 128, at most 32' >&2; exit 2; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTHONUNBUFFERED=1
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${hosts[0]}"
export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
root="${RESULT_ROOT:-${SCRATCH:?Set RESULT_ROOT or SCRATCH}/capacity-qwen3/scaling}"
run="$root/${SCALING_NODES}n_${GPUS_PER_NODE}gpn_ep${world}_${SLURM_JOB_ID}"
mkdir -p "$root"
mkdir "$run" # Refuse to mix an earlier run into this job.
exec > >(tee "$run/run.log") 2>&1
export SCALING_RUN_DIR="$run"
printf 'nodes=%s GPUs/node=%s total=%s hosts=%s\n' "$SCALING_NODES" "$GPUS_PER_NODE" "$world" "${hosts[*]}"
launch=(srun --nodes="$SCALING_NODES" --ntasks="$SCALING_NODES" --ntasks-per-node=1
        --gpus-per-node="$GPUS_PER_NODE" --cpu-bind=cores --gpu-bind=none --kill-on-bad-exit=1
        "$py" -m capacity_qwen.scaling_launch)
"$py" -m capacity_qwen.scaling_manifest "$run/config.json"
"${launch[@]}" -m capacity_qwen.scaling_preflight "$run/topology.json"
"${launch[@]}" -m capacity_qwen.ep_selftest --device cuda --output "$run/selftest.json"
dataset="${OPENBOOKQA_DIR:-$PWD/data/openbookqa}"
read -r -a methods <<< "${METHODS:-td ed ed_global ed_global_packed ed_budget}"
read -r -a gammas <<< "${GAMMAS:-0.75 1.0 1.25 1.5 2.0}"
# Exercise a tail batch with empty source ranks in the complete tiny model.
"${launch[@]}" -m capacity_qwen.ep_openbookqa --expected-world-size "$world" \
    --smoke --dataset-dir "$dataset" --split validation --limit "$((world + 1))" \
    --batch-size-per-rank 1 --methods "${methods[@]}" --gammas 1.0 \
    --warmup 1 --timing-repeats 1 --output "$run/smoke.json"
[[ "${SMOKE_ONLY:-0}" != 1 ]] || exit 0
: "${MODEL_SNAPSHOT:?Set the shared offline checkpoint path}"
[[ -f "$MODEL_SNAPSHOT/config.json" ]] || { echo 'Missing model config' >&2; exit 2; }
# Fixed GLOBAL batch by default; this keeps the total work per batch comparable.
global_batch="${GLOBAL_BATCH_SIZE:-256}"
((global_batch > 0 && global_batch % world == 0)) || { echo 'GLOBAL_BATCH_SIZE must be positive and divisible by world size' >&2; exit 2; }
batch=$((global_batch / world))
if [[ -n "${BATCH_SIZE_PER_RANK:-}" ]]; then batch="$BATCH_SIZE_PER_RANK"; fi
profile_args=()
if [[ "${PROFILE_PHASES:-1}" == 1 ]]; then
    profile_args=(--profile-phases --phase-repeats "${PHASE_REPEATS:-3}")
fi
"${launch[@]}" -m capacity_qwen.ep_openbookqa --expected-world-size "$world" \
    --snapshot "$MODEL_SNAPSHOT" --dataset-dir "$dataset" --split "${SPLIT:-test}" \
    --limit "${LIMIT:-500}" --batch-size-per-rank "$batch" \
    --methods "${methods[@]}" --gammas "${gammas[@]}" \
    --warmup "${WARMUP:-5}" --timing-repeats "${TIMING_REPEATS:-5}" \
    "${profile_args[@]}" \
    --output "$run/openbookqa.json"
"$py" -m capacity_qwen.openbookqa_report "$run/openbookqa.json" --output "$run/report"
printf 'Completed: %s\n' "$run"
