#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a one-node 4-GPU salloc}" "${SCRATCH:?}"
export DROP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_DIR="$(cd "$DROP_ROOT/../reference" && pwd)"
export OPENBOOKQA_DIR="${OPENBOOKQA_DIR:-$PROJECT_DIR/data/openbookqa}"
export VENV_PATH="${VENV_PATH:-$SCRATCH/venvs/capacity-qwen3-ep4}"
export VLLM_ENV="${VLLM_ENV:-$SCRATCH/venvs/obqa-engines/vllm-0.11.0}"
: "${MODEL_SNAPSHOT:?Set MODEL_SNAPSHOT to the pinned checkpoint directory}"
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]] || { echo "Expected a single 4-GPU node" >&2; exit 2; }
cd "$DROP_ROOT"
module load "${PYTORCH_MODULE:-pytorch/2.8.0}"
engine="${VLLM_ENV:?}/bin/python"
base="${VENV_PATH:?}/bin/python"
export PYTHONPATH="$DROP_ROOT/runtime:$PROJECT_DIR" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_PLUGINS=qwen_global_drop VLLM_USE_FLASHINFER_MOE_FP16=0
"$engine" -P -c 'import os; from pathlib import Path; from importlib.metadata import distribution; from importlib.util import find_spec
root=Path(os.environ["DROP_ROOT"],"runtime").resolve()
dist=distribution("qwen-global-drop")
if dist.version!="0.3.0" or Path(find_spec("vllm_global_drop").origin).resolve().parent!=root/"vllm_global_drop":
    raise SystemExit("Install the branch plugin with pip install --no-deps --no-build-isolation -e runtime")'

run="${QUALITY_RUN_DIR:-$SCRATCH/capacity-qwen3/results/ged_quality_b64_${SLURM_JOB_ID}}"
mkdir -p "$run"
run=$(cd "$run" && pwd)
exec 9>"$run/.active.lock"
flock -n 9 || { echo "Campaign is still active: $run" >&2; exit 2; }
if [[ -f "$run/validation.job" && "$(<"$run/validation.job")" != "$SLURM_JOB_ID" && ! -s "$run/selection.json" ]]; then
    # If the last process stopped after the last validation engine but before selection,
    # verify and lock the complete earlier cohort. Otherwise rerun the entire cohort together.
    complete=yes
    while read -r p g gr w name; do
        if [[ ! -s "$run/validation/$name.json" ]]; then complete=no; fi
    done < <("$base" scripts/quality_report.py plan "$run")
    if [[ $complete == no ]]; then
        echo "Incomplete validation on an earlier allocation; preserving $run and starting a new paired cohort."
        run="$run.restart-$SLURM_JOB_ID"
        mkdir -p "$run"
        exec 9>&-
        exec 9>"$run/.active.lock"
        flock -n 9 || { echo "Campaign is still active: $run" >&2; exit 2; }
    fi
fi
mkdir -p "$run/validation"
echo "Campaign directory: $run"
echo "Resume with QUALITY_RUN_DIR=$run bash scripts/quality.sh"
"$base" scripts/quality_report.py identity "$run"
if [[ ! -e "$run/validation.job" ]]; then printf '%s\n' "$SLURM_JOB_ID" > "$run/validation.job"; fi
step=(srun --nodes=1 --ntasks=1 --cpus-per-task=128 --gpus-per-node=4 --cpu-bind=cores --gpu-bind=none --kill-on-bad-exit=1)

prepare_split() {
    local split=$1 dir="$run/$1"
    mkdir -p "$dir"
    "$base" -m capacity_qwen.native_obqa prepare --dataset-dir "$OPENBOOKQA_DIR" --split "$split" \
        --snapshot "$MODEL_SNAPSHOT" --output "$dir/manifest.current.json"
    if [[ -f "$dir/manifest.json" ]]; then
        cmp "$dir/manifest.current.json" "$dir/manifest.json" || { echo "Manifest mismatch for $split" >&2; return 2; }
    else
        mv "$dir/manifest.current.json" "$dir/manifest.json"
    fi
}

run_case() {
    local split=$1 policy=$2 gamma=$3 groups=$4 cutoff=$5 name=$6
    local dir="$run/$split" attempt
    if [[ -f "$dir/$name.json" ]]; then
        "$base" scripts/quality_report.py verify "$run" "$split" "$name"
        echo "Verified completed $split $name"
        return
    fi
    attempt=$(mktemp -d "$dir/attempt-$name.XXXXXX")
    export QWEN_ED_POLICY="$policy" QWEN_ED_GAMMA="$gamma" QWEN_ED_GROUPS="$groups" QWEN_ED_MIN_WEIGHT="$cutoff"
    export QWEN_ED_AUDIT_DIR="$attempt/audit"
    mkdir "$QWEN_ED_AUDIT_DIR"
    echo "$(date -Is) $split $name : $attempt/engine.log"
    "${step[@]}" "$engine" scripts/run_obqa.py --v2-replay --snapshot "$MODEL_SNAPSHOT" \
        --manifest "$dir/manifest.json" --output "$dir/$name.json" --limit 500 \
        --batch-size 64 --warmup 5 --repeats 5 </dev/null 2>&1 | tee "$attempt/engine.log"
    "$base" scripts/quality_report.py verify "$run" "$split" "$name"
}

prepare_split validation
"$base" scripts/quality_report.py plan "$run" > "$run/validation.plan"
while read -r p g gr w name; do run_case validation "$p" "$g" "$gr" "$w" "$name"; done < "$run/validation.plan"
"$base" scripts/quality_report.py select "$run"
winner=$("$base" scripts/quality_report.py winner "$run")
if [[ -z "$winner" ]]; then echo "Test skipped. See $run/selection.json"; exit 0; fi
read -r p g gr w name <<< "$winner"
prepare_split test
run_case test "$p" "$g" "$gr" "$w" "$name"
"$base" scripts/quality_report.py finish "$run"
echo "Results: $run/validation.csv, $run/selection.json, $run/test_summary.json"
