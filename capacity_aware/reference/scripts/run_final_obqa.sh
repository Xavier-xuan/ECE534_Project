#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a one-node four-GPU allocation}" "${SCRATCH:?}" "${MODEL_SNAPSHOT:?}" "${VENV_PATH:?}"
cd "${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
mode="${1:-all}"
case "$mode" in all|custom|sglang|vllm|report) ;; *) echo 'Expected all/custom/sglang/vllm/report' >&2; exit 2;; esac
[[ ${SLURM_JOB_NUM_NODES:-1} == 1 ]] || { echo 'One node required' >&2; exit 2; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export SPLIT="${SPLIT:-test}" WARMUP="${WARMUP:-5}" TIMING_REPEATS="${TIMING_REPEATS:-5}"
root="${FINAL_DIR:-$SCRATCH/capacity-qwen3/results/final_${SPLIT}_${SLURM_JOB_ID}}"
mkdir -p "$root"
echo "Final experiment: $root"
py="$VENV_PATH/bin/python"
envs="${ENGINE_ENVS:-$SCRATCH/venvs/obqa-engines}"
if [[ $mode == report ]]; then exec "$py" -m capacity_qwen.final_obqa_report "$root"; fi
echo "$(date -Is) [prepare] building the 500-question manifest"
"$py" -m capacity_qwen.native_obqa prepare --snapshot "$MODEL_SNAPSHOT" --split "$SPLIT" \
    --dataset-dir "${OPENBOOKQA_DIR:-data/openbookqa}" --output "$root/manifest.json"
echo "$(date -Is) [prepare] manifest ready"
if [[ $mode == all || $mode == custom ]]; then
    [[ ! -d "$root/custom" ]] || { echo 'custom directory already exists; use a fresh FINAL_DIR or run individual engine modes' >&2; exit 2; }
    export METHODS="td ed ed_global ed_global_packed ed_budget" GAMMAS="${GAMMAS:-0.75 1.0 1.25 1.5 2.0}"
    export BATCH_SIZE_PER_RANK=64 LIMIT=500 PROFILE_PHASES=0 AUTO_REPORT=1 RESULT_DIR="$root/custom"
    bash scripts/run_openbookqa_highload.sh
fi
for name in vllm sglang; do
    [[ $mode == all || $mode == "$name" ]] || continue
    if [[ $name == vllm ]]; then rel=0.11.0; else rel=0.5.5; fi
    engine_py="$envs/$name-$rel/bin/python"
    [[ -x "$engine_py" ]] || { echo "Missing $engine_py; run setup_final_obqa_engines.sh on the login node" >&2; exit 2; }
    [[ ! -f "$root/$name.json" ]] || { echo "$name result already exists; use a fresh directory" >&2; exit 2; }
    echo "$(date -Is) [$name] requesting Slurm step (128 CPUs, 4 GPUs)"
    srun --ntasks=1 --cpus-per-task=128 --gpus-per-node=4 --cpu-bind=cores --gpu-bind=none --kill-on-bad-exit=1 \
        bash -c 'echo "$(date -Is) [step] started on $(hostname), id=${SLURM_STEP_ID:-?}"; exec "$@"' _ \
        env -u PYTHONPATH OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
        "$engine_py" -m capacity_qwen.native_obqa "$name" --manifest "$root/manifest.json" \
        --snapshot "$MODEL_SNAPSHOT" --warmup "$WARMUP" --repeats "$TIMING_REPEATS" --output "$root/$name.json" \
        2>&1 | tee "$root/$name.log"
done
if [[ $mode == all ]]; then "$py" -m capacity_qwen.final_obqa_report "$root"; fi
