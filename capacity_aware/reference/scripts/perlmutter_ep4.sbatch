#!/bin/bash -l
# Submit from the project root: sbatch -A YOUR_NERSC_ACCOUNT scripts/perlmutter_ep4.sbatch
#SBATCH --job-name=capacity-qwen3-ep4
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=00:30:00
#SBATCH --output=capacity-ep4-%j.out
#SBATCH --error=capacity-ep4-%j.err

set -euo pipefail

if [[ "${SLURM_JOB_NUM_NODES:-0}" != 1 || "${SLURM_NTASKS:-0}" != 1 ]]; then
    printf 'This launcher requires one node and one Slurm task; torchrun creates the four GPU ranks.\n' >&2
    exit 2
fi

# Slurm stores a temporary copy of this script; do not derive the project from
# BASH_SOURCE here. Submit from the project root or explicitly set PROJECT_DIR.
project_dir="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit with sbatch from the project root}}"
cd -- "$project_dir"
[[ -f capacity_qwen/ep_bench.py ]] || { printf 'PROJECT_DIR must contain capacity_qwen/ep_bench.py\n' >&2; exit 2; }
: "${VENV_PATH:?Export VENV_PATH to the Linux environment created by scripts/setup_perlmutter.sh}"
[[ -x "$VENV_PATH/bin/python" ]] || { printf 'VENV_PATH/bin/python is not executable\n' >&2; exit 2; }

if [[ -z "${PYTORCH_MODULE:-}" && -f "$VENV_PATH/.capacity-qwen3-pytorch-module" ]]; then
    IFS= read -r PYTORCH_MODULE < "$VENV_PATH/.capacity-qwen3-pytorch-module" || true
fi
if [[ -n "${PYTORCH_MODULE:-}" ]]; then
    type module >/dev/null 2>&1 || { printf 'The module command is unavailable in this batch shell\n' >&2; exit 2; }
    module load "$PYTORCH_MODULE"
fi

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

task="${TASK:-bench}"
scope="${SCOPE:-layer}"
normalization="${NORMALIZATION:-qwen}"
case "$task" in bench|chat|openbookqa) ;; *) printf 'TASK must be bench, chat or openbookqa\n' >&2; exit 2 ;; esac
case "$scope" in layer|full) ;; *) printf 'SCOPE must be layer or full\n' >&2; exit 2 ;; esac
case "$normalization" in qwen|paper) ;; *) printf 'NORMALIZATION must be qwen or paper\n' >&2; exit 2 ;; esac

if [[ "${SELFTEST_ONLY:-0}" != 1 && "${SMOKE:-0}" != 1 ]]; then
    : "${MODEL_SNAPSHOT:?Export the exact local HF snapshot directory before submitting}"
    [[ -f "$MODEL_SNAPSHOT/config.json" ]] || { printf 'MODEL_SNAPSHOT/config.json was not found\n' >&2; exit 2; }
fi

python_path="$VENV_PATH/bin/python"
# Only ONE srun task starts torchrun. Its four children use LOCAL_RANK=0..3.
# Do not change this to four srun tasks or --gpus-per-task=1.
launch=(srun --ntasks=1 --cpu-bind=cores --gpu-bind=none --kill-on-bad-exit=1
        "$python_path" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4)

result_dir="${RESULT_DIR:-${SCRATCH:?Set RESULT_DIR or SCRATCH}/capacity-qwen3/results}"
mkdir -p -- "$result_dir"
if [[ "${RUN_SELFTEST:-1}" == 1 || "${SELFTEST_ONLY:-0}" == 1 ]]; then
    "${launch[@]}" -m capacity_qwen.ep_selftest --device cuda --output "$result_dir/ep4_selftest_${SLURM_JOB_ID}.json"
fi
if [[ "${SELFTEST_ONLY:-0}" == 1 ]]; then
    exit 0
fi

if [[ "$task" == openbookqa ]]; then
    module_name=capacity_qwen.ep_openbookqa
    report_module=capacity_qwen.openbookqa_report
    output_json="${OUTPUT_JSON:-$result_dir/ep4_openbookqa_${SLURM_JOB_ID}.json}"
    args=(--expected-world-size 4 --dataset-dir "${OPENBOOKQA_DIR:-$project_dir/data/openbookqa}"
          --split test --gammas 0.5 1.0 1.5 2.0 --methods ed --warmup 2
          --max-prompt-tokens 2048 --output "$output_json")
elif [[ "$task" == chat ]]; then
    module_name=capacity_qwen.ep_chat
    report_module=capacity_qwen.ep_chat_report
    output_json="${OUTPUT_JSON:-$result_dir/ep4_chat_${SLURM_JOB_ID}.json}"
    args=(--expected-world-size 4 --gamma 1.0 --ed-mode prefill
          --max-new-tokens 128 --repeats 1 --output "$output_json")
else
    module_name=capacity_qwen.ep_bench
    report_module=capacity_qwen.ep_report
    output_json="${OUTPUT_JSON:-$result_dir/ep4_${scope}_${normalization}_${SLURM_JOB_ID}.json}"
    args=(--scope "$scope" --expected-world-size 4 --normalization "$normalization"
          --tokens-per-rank 1024 4096 --gammas 0.5 1.0 1.5 2.0 --warmup 3 --repeats 10
          --output "$output_json")
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    args+=(--smoke)
else
    args+=(--snapshot "$MODEL_SNAPSHOT")
fi

# Track the exact last --output override so reporting never reads an older run.
# Both documented argparse spellings are supported; do not abbreviate --output.
extra_args=("$@")
for ((index=0; index<${#extra_args[@]}; index++)); do
    case "${extra_args[index]}" in
        --output)
            if ((index + 1 >= ${#extra_args[@]})); then
                printf '%s\n' '--output requires a path' >&2
                exit 2
            fi
            output_json="${extra_args[index+1]}"
            index=$((index + 1))
            ;;
        --output=*) output_json="${extra_args[index]#--output=}" ;;
    esac
done
[[ -n "$output_json" ]] || { printf '%s\n' '--output must not be empty' >&2; exit 2; }

# Extra CLI arguments override the defaults above (e.g. --tokens-per-rank 512).
"${launch[@]}" -m "$module_name" "${args[@]}" "${extra_args[@]}"
printf 'Completed. Rank 0 result: %s\n' "$output_json"
if [[ "${AUTO_REPORT:-1}" == 1 ]]; then
    report_dir="${REPORT_DIR:-${output_json%.json}_report}"
    # The four GPU workers have exited. Plotting uses only this CPU process.
    "$python_path" -m "$report_module" "$output_json" --output "$report_dir"
    printf 'Report: %s\n' "$report_dir"
fi
