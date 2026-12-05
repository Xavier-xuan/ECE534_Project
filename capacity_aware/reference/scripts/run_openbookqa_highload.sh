#!/usr/bin/env bash
# Run inside an existing one-node, four-GPU interactive Slurm allocation.
# Uses the current project and Linux environment, without downloading weights.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf 'Run this script inside an existing four-GPU Slurm allocation.\n' >&2
    exit 2
fi
if [[ "${SLURM_JOB_NUM_NODES:-1}" != 1 ]]; then
    printf 'This launcher requires one node with four allocated GPUs.\n' >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="${PROJECT_DIR:-$(cd -- "$script_dir/.." && pwd)}"
cd -- "$project_dir"
[[ -f capacity_qwen/ep_openbookqa.py ]] || { printf 'PROJECT_DIR does not contain capacity_qwen/ep_openbookqa.py\n' >&2; exit 2; }
: "${VENV_PATH:?Export VENV_PATH to the existing Linux environment}"
: "${MODEL_SNAPSHOT:?Export MODEL_SNAPSHOT to the complete local Qwen3 checkpoint}"
python_path="$VENV_PATH/bin/python"
[[ -x "$python_path" ]] || { printf 'VENV_PATH/bin/python is not executable\n' >&2; exit 2; }
[[ -f "$MODEL_SNAPSHOT/config.json" && -f "$MODEL_SNAPSHOT/model.safetensors.index.json" ]] || {
    printf 'MODEL_SNAPSHOT must contain config.json and model.safetensors.index.json\n' >&2
    exit 2
}

if [[ -z "${PYTORCH_MODULE:-}" && -f "$VENV_PATH/.capacity-qwen3-pytorch-module" ]]; then
    IFS= read -r PYTORCH_MODULE < "$VENV_PATH/.capacity-qwen3-pytorch-module" || true
fi
if [[ -n "${PYTORCH_MODULE:-}" ]]; then
    type module >/dev/null 2>&1 || { printf 'The module command is unavailable; restore the existing PyTorch environment first.\n' >&2; exit 2; }
    module load "$PYTORCH_MODULE"
fi

batch_size="${BATCH_SIZE_PER_RANK:-16}"
timing_repeats="${TIMING_REPEATS:-5}"
split="${SPLIT:-validation}"
limit="${LIMIT:-500}"
warmup="${WARMUP:-5}"
for value in "$batch_size" "$timing_repeats" "$limit"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { printf 'BATCH_SIZE_PER_RANK, TIMING_REPEATS and LIMIT must be positive integers.\n' >&2; exit 2; }
done
[[ "$warmup" =~ ^(0|[1-9][0-9]*)$ ]] || { printf 'WARMUP must be a nonnegative integer.\n' >&2; exit 2; }
case "$split" in validation|test) ;; *) printf 'SPLIT must be validation or test.\n' >&2; exit 2 ;; esac
if ((limit > 500)); then
    printf 'OpenBookQA validation/test each contains 500 questions; LIMIT cannot exceed 500.\n' >&2
    exit 2
fi

dataset_dir="${OPENBOOKQA_DIR:-$project_dir/data/openbookqa}"
[[ -f "$dataset_dir/manifest.json" && -f "$dataset_dir/$split.jsonl" ]] || {
    printf 'Offline dataset missing: %s/manifest.json or %s/%s.jsonl\n' "$dataset_dir" "$dataset_dir" "$split" >&2
    printf 'Prepare it with: "$VENV_PATH/bin/python" -m capacity_qwen.openbookqa_data --output-dir "$OPENBOOKQA_DIR"\n' >&2
    exit 2
}

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

help_text="$("$python_path" -m capacity_qwen.ep_openbookqa --help)"
for flag in --batch-size-per-rank --timing-repeats --methods; do
    if [[ "$help_text" != *"$flag"* ]]; then
        printf 'The deployed evaluator does not support %s. Upload the complete high-load source update before running.\n' "$flag" >&2
        exit 2
    fi
done

read -r -a methods <<< "${METHODS:-td ed}"
read -r -a gammas <<< "${GAMMAS:-1.0 2.0}"
profile_args=()
if [[ "${PROFILE_PHASES:-0}" == 1 ]]; then
    [[ "$help_text" == *"--profile-phases"* ]] || { echo 'Upload the phase profiling evaluator first.' >&2; exit 2; }
    profile_args=(--profile-phases --phase-repeats "${PHASE_REPEATS:-3}")
fi
result_dir="${RESULT_DIR:-${SCRATCH:?Export RESULT_DIR or SCRATCH}/capacity-qwen3/results}"
mkdir -p -- "$result_dir"
run_stamp="$(date +%Y%m%d-%H%M%S)_$$"
output_json="$result_dir/ep4_openbookqa_${split}${limit}_b${batch_size}_r${timing_repeats}${RUN_SUFFIX:-}_${SLURM_JOB_ID}_${run_stamp}.json"
log_path="${output_json%.json}.log"
[[ ! -e "$output_json" && ! -e "$log_path" ]] || { printf 'Refusing to overwrite an existing result.\n' >&2; exit 2; }

printf 'Split=%s questions=%s batch/GPU=%s repeats=%s\n' "$split" "$limit" "$batch_size" "$timing_repeats"
printf 'Result: %s\n' "$output_json"
# One srun task starts four torchrun children. Every child must see all four GPUs.
srun --ntasks=1 --cpus-per-task=128 --gpus-per-node=4 \
    --cpu-bind=cores --gpu-bind=none --kill-on-bad-exit=1 \
    "$python_path" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=4 \
    -m capacity_qwen.ep_openbookqa \
    --snapshot "$MODEL_SNAPSHOT" --dataset-dir "$dataset_dir" \
    --split "$split" --limit "$limit" \
    --batch-size-per-rank "$batch_size" --timing-repeats "$timing_repeats" \
    --methods "${methods[@]}" --gammas "${gammas[@]}" --warmup "$warmup" \
    "${profile_args[@]}" \
    --output "$output_json" 2>&1 | tee "$log_path"

printf 'Completed result: %s\n' "$output_json"
if [[ "${AUTO_REPORT:-1}" == 1 ]]; then
    "$python_path" -m capacity_qwen.openbookqa_report "$output_json" \
        --output "${output_json%.json}_report"
fi
