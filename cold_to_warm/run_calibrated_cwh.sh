#!/usr/bin/env bash
# One untimed CWH-off calibration and fresh timed CWH treatment per repeat.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CWH_PROJECT_ROOT=${CWH_PROJECT_ROOT:-$root}
export CWH_ENV_FILE=${CWH_ENV_FILE:-$root/cold_to_warm/env_calibrated_cwh.sh}
source "$CWH_ENV_FILE" vllm
variant=$1
repeats=$2
case $variant in
  native_cwh|kernel_cwh) unset MOE_GED_GAMMA ;;
  combined_g*) : "${MOE_GED_GAMMA:?Run through the Combined sweep or set the GED capacity factor}" ;;
  *) echo "Unsupported CWH variant: $variant" >&2; exit 1 ;;
esac
export CWH_PORT=${CWH_PORT:-8012} CWH_RPC_PORT=${CWH_RPC_PORT:-13346}
export CWH_VARIANT="$variant" MOE_CWH_EXPERIMENT=1
if [ "${ATTN_TP:-1}" != 1 ] || ! [[ $repeats =~ ^[1-9][0-9]*$ ]]; then
  echo "CWH calibration requires ATTN_TP=1 and a positive number of repeats" >&2
  exit 1
fi
nodes=${SLURM_JOB_NUM_NODES:-$(scontrol show job "$SLURM_JOB_ID" | grep -oP '\bNumNodes=\K\d+')}
ep=$((4 * nodes))
case $ep in
  4|8|16) ;;
  *) echo "CWH calibration supports EP4, EP8 and EP16" >&2; exit 1 ;;
esac
prompts=${NUM_PROMPTS:-$((200 * ep))}
calibration_prompts=${CWH_CALIBRATION_PROMPTS:-$((16 * ep))}
dataset=${DATASET:-$PROJ/data/sharegpt_in1024_out512.jsonl}
output=${CWH_RESULTS_ROOT:-$PROJ/results/combined_calibrated}/$variant/vllm/ngpu$ep/natural
mkdir -p "$output"
run_dir="$(mktemp -d "$output/job-${SLURM_JOB_ID:-local}-XXXXXXXX")"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
unset MOE_CWH_POLICY MOE_CWH_FRACTION MOE_CWH_CAPTURE_DIR
for repeat in $(seq 1 "$repeats"); do
  dest="$run_dir/rep$repeat"
  cal="$dest/calibration"
  trace="$cal/capture"
  mkdir -p "$trace"
  started=$SECONDS
  python "$root/cold_to_warm/tools/fit_combined_policy.py" prepare \
    "$dataset" "$cal" "$prompts" "$calibration_prompts" "$repeat"
  OUT="$cal" MOE_CWH_CAPTURE_DIR="$trace" CWH_CALIBRATION_PROMPTS="$calibration_prompts" \
    bash "$root/cold_to_warm/bench_calibrated_cwh.sh" cwh-calibration "$nodes"
  fit=(python "$root/cold_to_warm/tools/fit_combined_policy.py" fit "$trace" "$dest/policy.json" "$ep")
  if [ "${CWH_GED_DIAGNOSTICS:-0}" = 1 ] && [ -n "${MOE_GED_GAMMA:-}" ]; then
    fit+=(--ged-report "$dest/ged_diagnostics.json")
  fi
  "${fit[@]}"
  printf '%s\n' "$((SECONDS - started))" > "$dest/calibration_seconds.txt"
  if [ "${CWH_CALIBRATION_ONLY:-0}" = 1 ]; then continue; fi
  policy="$dest/policy.json"
  policy_sha="$(python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$policy")"
  OUT="$dest" DATASET="$dataset" NUM_PROMPTS="$prompts" MOE_CWH_POLICY="$policy" \
    CWH_POLICY_SHA256="$policy_sha" CWH_REPEAT="$repeat" \
    bash "$root/cold_to_warm/bench_calibrated_cwh.sh" time "$nodes"
done
echo "Calibrated CWH results: $run_dir"
