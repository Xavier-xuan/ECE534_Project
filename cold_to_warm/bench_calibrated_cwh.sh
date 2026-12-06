#!/usr/bin/env bash
# Keep instrumentation and results for the two CWH phases out of the team runner.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${CWH_ENV_FILE:?Set by the CWH runner}" vllm
mode=$1
nodes=$2
ngpu=$((4 * nodes))
url="http://127.0.0.1:$CWH_PORT"
unset VLLM_MOE_ROUTING_SIMULATION_STRATEGY RC_ROUTING_STRATEGY RC_RECORD
monitor_prompts=${CWH_MONITOR_PROMPTS:-0}
monitor_during_time=${CWH_MONITOR_DURING_TIME:-0}
if [ "$mode" = time ] && { [ "$monitor_prompts" -gt 0 ] || [ "$monitor_during_time" = 1 ]; }; then
  export RC_RECORD=1
fi
if curl -s --max-time 2 "$url/health" > /dev/null; then
  echo "CWH API port $CWH_PORT is already in use" >&2
  exit 1
fi

launch=(srun -N "$nodes" -n "$nodes" --ntasks-per-node=1 --gpus-per-node=4 --overlap)
if [ "$nodes" -eq 1 ]; then launch+=(-w "$(hostname)"); fi
"${launch[@]}" \
  bash "$root/cold_to_warm/serve_calibrated_cwh.sh" > "$OUT/server_$mode.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
started=$SECONDS
until curl -sf --max-time 2 "$url/health" > /dev/null; do
  if ! kill -0 "$server" 2>/dev/null || (( SECONDS - started >= 1800 )); then
    echo "CWH server was not ready: $OUT/server_$mode.log" >&2
    exit 1
  fi
  sleep 10
done

bench() {
  local dataset=$1 prompts=$2
  shift 2
  vllm bench serve --backend vllm --base-url "$url" \
    --model "$MODEL" --dataset-name custom --dataset-path "$dataset" \
    --custom-output-len 512 --skip-chat-template --disable-shuffle \
    --num-prompts "$prompts" --request-rate inf --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el "$@"
}

verify_requests() {
  python -c 'import json,sys; j=json.load(open(sys.argv[1])); sys.exit("Incomplete CWH benchmark requests" if j["failed"] or j["completed"]!=int(sys.argv[2]) else 0)' \
    "$1" "$2"
}

verify_policy() {
  python -c 'import hashlib,sys; sys.exit("CWH policy changed during the repeat" if hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()!=sys.argv[2] else 0)' \
    "${MOE_CWH_POLICY:?Required for the CWH benchmark}" "${CWH_POLICY_SHA256:?Missing CWH policy fingerprint}"
}

record() {
  local method=$1 body
  if [ "$method" = rc_dump ]; then
    body="$(python -c 'import json,sys; print(json.dumps(dict(method=sys.argv[1], args=[sys.argv[2]])))' "$method" "$2")"
  else
    body="{\"method\":\"$method\"}"
  fi
  curl -sf -X POST "$url/collective_rpc" -H 'Content-Type: application/json' -d "$body"
}

if [ "$mode" = cwh-calibration ]; then
  : "${MOE_CWH_CAPTURE_DIR:?Required for calibration}"
  : "${CWH_CALIBRATION_PROMPTS:?Required for calibration}"
  bench "$OUT/train.jsonl" "$ngpu" > "$OUT/warmup_cwh-calibration.log" 2>&1
  for split in train holdout; do
    printf '%s\n' "$split" > "$MOE_CWH_CAPTURE_DIR/active_split.new"
    mv "$MOE_CWH_CAPTURE_DIR/active_split.new" "$MOE_CWH_CAPTURE_DIR/active_split"
    bench "$OUT/$split.jsonl" "$CWH_CALIBRATION_PROMPTS" \
      --save-result --result-dir "$OUT" --result-filename "$split-result.json" \
      > "$OUT/$split.log" 2>&1
    rm -f "$MOE_CWH_CAPTURE_DIR/active_split"
    verify_requests "$OUT/$split-result.json" "$CWH_CALIBRATION_PROMPTS"
  done
  exit 0
fi
if [ "$mode" != time ]; then
  echo "Unexpected CWH benchmark mode: $mode" >&2
  exit 1
fi

bench "$DATASET" "$((32 * ngpu))" > "$OUT/warmup_time.log" 2>&1
verify_policy
if [ "$monitor_during_time" = 1 ]; then record rc_start; fi
bench "$DATASET" "$NUM_PROMPTS" --save-result --result-dir "$OUT" --result-filename run1.json \
  --metadata strategy=natural ngpu="$ngpu" rep="$CWH_REPEAT" attn_tp=1 all2all="${ALL2ALL:-default}" \
             cwh_policy_sha256="$CWH_POLICY_SHA256" \
  > "$OUT/bench_run1.log" 2>&1
verify_requests "$OUT/run1.json" "$NUM_PROMPTS"
verify_policy
if [ "$monitor_during_time" = 1 ]; then
  record rc_stop
  record rc_dump "$OUT/cwh_timed_load_rank{rank}.npz"
fi
if [ "$monitor_prompts" -gt 0 ]; then
  record rc_start
  bench "$DATASET" "$monitor_prompts" > "$OUT/cwh_monitor_bench.log" 2>&1
  record rc_stop
  record rc_dump "$OUT/cwh_monitor_rank{rank}.npz"
fi
if [ "${QUALITY:-1}" = 1 ]; then
  python "$root/bench/gsm8k_check.py" --url "$url" --model "$MODEL" \
    --data "$PROJ/data/gsm8k/main/test-00000-of-00001.parquet" -n 1319 \
    --workers "$((64 * ngpu))" > "$OUT/gsm8k.log" 2>&1
  python "$root/cold_to_warm/tools/evaluate_openbookqa.py" --base-url "$url" \
    --model "$MODEL" --mode "$CWH_VARIANT" --dataset "$PROJ/data/openbookqa/validation.jsonl" \
    --workers "$((64 * ngpu))" --timeout 600 --output-prefix "$OUT/obqa" > "$OUT/obqa.log" 2>&1
fi
