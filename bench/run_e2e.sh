#!/bin/bash
# One routing strategy, end to end, inside a Slurm allocation (run on node 0).
#   bench/run_e2e.sh <strategy> [mode] [reps]
#     strategy: natural | balanced | zipf_<alpha>
#     mode:     time  (default) warmup + <reps> timed runs, results JSON
#               stats one run with the expert-load recorder, counts .npz
#               profile torch-profiler traces of the first 80 steps of a run
# QUALITY=1 (time mode): after the timed runs, on the same server, GSM8K
# (all 1319 test questions) and OpenBookQA (500 validation questions) with
# 64 concurrent requests per GPU, so the routing sees a loaded batch.
# FRAMEWORK=vllm (default) or sglang picks slurm/serve_<framework>.sh; the
# benchmark client is always vllm bench serve. ATTN_TP / ALL2ALL pick the EP
# strategy (see the serve scripts); all other serving parameters are defaults.
set -euo pipefail
source /pscratch/sd/x/xuanyu/moe_imbalance/env.sh vllm
FRAMEWORK=${FRAMEWORK:-vllm}

STRATEGY=$1
MODE=${2:-time}
REPS=${3:-2}
# SLURM_JOB_NUM_NODES is unset inside steps started with srun --jobid.
NNODES=${SLURM_JOB_NUM_NODES:-$(scontrol show job "$SLURM_JOB_ID" | grep -oP '\bNumNodes=\K\d+')}
NGPU=$((4 * NNODES))
NUM_PROMPTS=${NUM_PROMPTS:-$((200 * NGPU))}
DATASET=${DATASET:-$PROJ/data/sharegpt_in1024_out512.jsonl}
OUT=${OUT:-${RESULTS_ROOT:-$PROJ/results/e2e}/${FRAMEWORK}/ngpu${NGPU}/${STRATEGY}}
mkdir -p "$OUT"

# Routing strategy: vLLM's own switch (strategies registered by
# routing_control/vllm_plugin.py) or routing_control/sglang_plugin.py.
if [ "$STRATEGY" = natural ]; then
  unset VLLM_MOE_ROUTING_SIMULATION_STRATEGY RC_ROUTING_STRATEGY
elif [ "$FRAMEWORK" = vllm ]; then
  export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=$STRATEGY
else
  export RC_ROUTING_STRATEGY=$STRATEGY
fi
if [ "$MODE" = stats ]; then export RC_RECORD=1; else unset RC_RECORD; fi
if [ "$MODE" = profile ]; then
  export VLLM_EXTRA_ARGS="--profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"$OUT/traces\",\"torch_profiler_with_stack\":false,\"max_iterations\":80}"
fi

# Single node: pin the server to this host (the client polls localhost); in a
# multi-node allocation srun could otherwise pick another node.
PIN=(); [ "$NNODES" -eq 1 ] && PIN=(-w "$(hostname)")
srun -N "$NNODES" -n "$NNODES" "${PIN[@]}" --ntasks-per-node=1 --gpus-per-node=4 --overlap \
  "$PROJ/slurm/serve_${FRAMEWORK}.sh" > "$OUT/server_${MODE}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT

until curl -sf localhost:8000/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died, see $OUT/server_${MODE}.log"; exit 1; }
  sleep 10
done

bench() {  # bench <num_prompts> [extra args...]
  local n=$1; shift
  vllm bench serve --backend vllm --base-url http://localhost:8000 \
    --model "$MODEL" --dataset-name custom --dataset-path "$DATASET" \
    --custom-output-len 512 --skip-chat-template --disable-shuffle \
    --num-prompts "$n" --request-rate inf --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el "$@"
}
rpc() {  # rpc <method> [arg]
  local body="{\"method\": \"$1\""
  [ $# -gt 1 ] && body+=", \"args\": [\"$2\"]"
  curl -sf -X POST localhost:8000/collective_rpc \
    -H 'Content-Type: application/json' -d "$body}"
  echo
}

bench $((32 * NGPU)) > "$OUT/warmup_${MODE}.log" 2>&1

if [ "$MODE" = profile ]; then
  curl -sf -X POST localhost:8000/start_profile
  bench $((128 * NGPU)) > "$OUT/profile_bench.log" 2>&1
  curl -sf -X POST localhost:8000/stop_profile
  sleep 30  # traces are written asynchronously
elif [ "$MODE" = stats ]; then
  rpc rc_start
  bench "$NUM_PROMPTS" > "$OUT/stats_bench.log" 2>&1
  rpc rc_stop
  rpc rc_dump "$OUT/expert_counts_rank{rank}.npz"
else
  for r in $(seq 1 "$REPS"); do
    bench "$NUM_PROMPTS" --save-result --result-dir "$OUT" \
      --result-filename "run${r}.json" \
      --metadata strategy="$STRATEGY" ngpu="$NGPU" rep="$r" \
      attn_tp="${ATTN_TP:-1}" all2all="${ALL2ALL:-default}" \
      > "$OUT/bench_run${r}.log" 2>&1
  done
  if [ "${QUALITY:-0}" = 1 ]; then
    python "$PROJ/bench/gsm8k_check.py" --data "$PROJ/data/gsm8k/main/test-00000-of-00001.parquet" \
      -n 1319 --workers $((64 * NGPU)) > "$OUT/gsm8k.log" 2>&1 || echo "gsm8k failed"
    python "$PROJ/cold_to_warm/tools/evaluate_openbookqa.py" --base-url http://localhost:8000 \
      --model "$MODEL" --mode "$(basename "$(dirname "$(dirname "$(dirname "$OUT")")")")" \
      --dataset "$PROJ/data/openbookqa/validation.jsonl" --workers $((64 * NGPU)) \
      --timeout 600 --output-prefix "$OUT/obqa" > "$OUT/obqa.log" 2>&1 || echo "obqa failed"
    rm -f "$OUT/obqa.questions.jsonl"  # resume journal; obqa.csv has every answer
  fi
fi
echo "done: $OUT"
