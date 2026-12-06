# Fixed-budget expert replication in vLLM

## Per-run calibration in Combined (vLLM 0.32)

The existing Combined sweep entry point calibrates every timed repeat of
`native_cwh`, `kernel_cwh`, and `combined_g*`. The `vllm`, `kernel`, and
`kernel_ged_g*` arms still use the team benchmark, same flags and result paths.
From an existing Slurm allocation, point it at the Combined checkout and its
vLLM environment:

```bash
export CWH_PROJECT_ROOT="$PWD"
VARIANTS="kernel_ged_g1.5 combined_g1.5" REPS=2 QUALITY=1 bash slurm/combined_sweep.sbatch
```

`DATASET` can override the custom JSONL. Keep `NUM_PROMPTS` timed prompts at
the front and at least `2 * CWH_CALIBRATION_PROMPTS` distinct, unused prompts
after them (the calibration default is 16 prompts per GPU per split).
An optional `CWH_ENV_FILE` can point to your serving environment setup, and
`CWH_MODEL` overrides the checkpoint in the bundled environment.

Each repeat starts an untimed CWH-off calibration server in eager mode:
Native for `native_cwh`, Kernel for `kernel_cwh`, and Kernel + GED for
`combined_g*`. It captures source-local logits and Top-8 routing and checks
the actual linear EP map. The fitter uses native Top-8 for the first two
variants and the unchanged GED reference for Combined. A new layer rule
must pass the train and holdout gates.
A fresh treatment server then loads that repeat's policy and performs the
ordinary warm-up, timed benchmark and optional QA. The runner checks the
policy fingerprint before and after timing and records it in the result.
The output under
`results/combined_calibrated/` contains the inputs, policy, calibration
elapsed time, serving logs and the benchmark/QA results. Calibrated EP4,
EP8 and EP16 policies use their own placements. The cold-mass threshold is
a screening proxy, so use paired QA to evaluate actual accuracy.

The CWH runner uses separate API/RPC ports and a CWH-specific compile cache.
For load diagnostics use `CWH_MONITOR_PROMPTS` or
`CWH_MONITOR_DURING_TIME=1` only on diagnostic CWH runs. Use the default
uninstrumented runs for headline throughput. The recorder has a bounded step
buffer; omit its last bucket if the buffer reached capacity.
`CWH_GED_DIAGNOSTICS=1` optionally exports an aggregate CWH-off replay report
for GED readers. It contains kept calls, rank loads, and zero-capacity counts,
with no request text or logits. It uses the existing calibration samples and
does not launch any additional GPU workloads.

I built CWH for Qwen3-30B-A3B. CWH sends work from a cold expert to a warm expert and uses the cold expert's weight slot for a copy of a hot expert on another GPU. The model still uses 128 physical expert slots per layer. This release keeps the V4.6 serving code and its policy for 19 of the 48 MoE layers.

At model load, the hot weights are placed in both slots. During inference, the fused Triton kernel reads the router logits, selects the top eight logical experts, and writes the final physical IDs and routing weights in one launch. It maps a cold ID to the warm ID and can send a hot assignment to the copy. The router projection, expert matrix multiplication, and GPU communication use the existing vLLM path.

## Recorded results

V4.6 used one Perlmutter node with four A100 80 GB GPUs. Each serving arm used the same 800 short and 800 long ShareGPT requests, 256 output tokens per request, and concurrency 16. Quality used 500 OpenBookQA validation questions.

| V4.6 arm | Short tok/s | Long tok/s | Pooled tok/s | OpenBookQA | Slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 334.29 | 328.56 | 331.40 | 81.4% | 128 |
| Old static CWH | 324.18 | 317.61 | 320.86 | 81.2% | 128 |
| Fused CW | 320.75 | 329.79 | 325.21 | 81.2% | 128 |
| Fused CWH | 334.64 | 328.53 | 331.56 | 80.8% | 128 |

Pooled throughput equals total output tokens divided by total measured time across the two workloads. On this run, fusion improved the old static path by 3.33%. Enabling the hot replica on the fused layout added 1.95% over Fused CW. Fused CWH was 0.047% above Native, a practical tie in one repeat. The long result was 0.01% below Native. Accuracy was 404/500 for Fused CWH and 407/500 for Native. Run-to-run standard deviation is unavailable for the archived R0 run.

| V4.6 tail latency (ms) | Native | Fused CWH |
| --- | ---: | ---: |
| Short p95 time to first token | 142.45 | 143.36 |
| Long p95 time to first token | 176.12 | 175.33 |
| Short p95 time per output token | 49.29 | 49.52 |
| Long p95 time per output token | 49.74 | 50.06 |

The [V4.6 data](results/v46_serving_r0.json) include routing parity, tail latency, and paired QA counts. The [V4.3.2 baseline data](results/v432_baselines_r0.json) come from an earlier run. EPLB-4 and the EPLB-0 long test used a different allocation from Native in V4.3.2. The [follow-up data](results/followup_summary.json) cover placement, multiple copies, and GPU replay. V4.9.1 was a replay-only study.

## Run on Perlmutter

Use the `vllm/vllm-openai:v0.13.0` Shifter image and one four-GPU A100 80 GB node. Keep the image’s Torch and Triton versions. Stage these inputs on scratch first:

| Input | Example path on the login node |
| --- | --- |
| Hugging Face-format Qwen3-30B-A3B BF16 checkpoint and tokenizer | `$SCRATCH/qwen3_real/models/Qwen3-30B-A3B` |
| ShareGPT conversations JSON | `$SCRATCH/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json` |
| OpenBookQA validation JSON or JSONL with 500 questions | `$SCRATCH/openbookqa/validation.jsonl` |

Download the model and datasets where Hugging Face is reachable. Use a download environment with `huggingface_hub` and `datasets`. The [Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-30B-A3B), [ShareGPT file](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/main/ShareGPT_V3_unfiltered_cleaned_split.json), and [OpenBookQA dataset](https://huggingface.co/datasets/allenai/openbookqa) are public.

```bash
hf download Qwen/Qwen3-30B-A3B \
  --local-dir "$SCRATCH/qwen3_real/models/Qwen3-30B-A3B"
hf download anon8231489123/ShareGPT_Vicuna_unfiltered \
  ShareGPT_V3_unfiltered_cleaned_split.json --repo-type dataset --local-dir "$SCRATCH/sharegpt"

python3 - "$SCRATCH/openbookqa/validation.jsonl" <<'PY'
import json
from pathlib import Path
import sys
from datasets import load_dataset

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
rows = load_dataset("allenai/openbookqa", "main", split="validation")
assert len(rows) == 500
with out.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
```

Use the original local inputs for a byte-for-byte check. Downloaded revisions or different JSON serialization may have different fingerprints.

Run from this directory. Set `NERSC_GPU_ACCOUNT` to your GPU project account.

```bash
salloc -A "$NERSC_GPU_ACCOUNT" -C 'gpu&hbm80g' -q interactive \
  -N 1 --gpus=4 -t 04:00:00

bash run_perlmutter.sh --suite full --repeats 1 --minutes 230 \
  --model /work/qwen3_real/models/Qwen3-30B-A3B \
  --sharegpt /work/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json \
  --qa /work/openbookqa/validation.jsonl \
  --run /work/cwh_runs/v46-full-r1
```

The launcher mounts your scratch directory as `/work`. The first run prepares conversation-disjoint ShareGPT splits with the original seed and tokenizer rules. You can also use `--workloads /work/path/to/splits` instead of `--sharegpt`. Supply `test_short.jsonl`, `test_long.jsonl`, and `validation_mixed.jsonl`. Each row should have a unique `request_id` and a string `prompt`. The test files each need 800 prompts. Use a separate validation set for the live routing check. Add `--reference-inputs` to require the archived files, model metadata, policy, and QA hashes in [reference inputs](results/v46_reference_inputs.json). Without that flag, a run records whether those inputs match.

### Comparison choices

| Suite | Arms | What it measures |
| --- | --- | --- |
| `full` | Native, EPLB-0, EPLB-4, old static CWH, Fused CW, Fused CWH | Short and long serving, latency, and OpenBookQA. Six arms × three workloads per repeat |
| `fusion` | Native, old static CWH, Fused CW, Fused CWH | The archived V4.6 serving matrix. Four arms × three workloads per repeat |
| `phase` | Native, Fused CW, Fused CWH | First-token latency on 128 short and 128 long prompts with one output token. A separate 256-token run on the same prompts gives streaming TPOT. These metrics include the serving stack and act as phase proxies |

Fused CW uses the same layout and remaps cold routes to W, with all hot work at the original expert. It controls for layout and fusion when measuring the replica. EPLB-0 allows rearrangement with 128 slots and EPLB-4 adds four slots. The report records detected EPLB updates during warmup and timing. Use one allocation for a full block when feasible. Run `--repeats 3` in a new directory to estimate repeat variability. Each repeat rotates arm order and reverses it for long workloads.

Before serving measurements, the runner checks fused routing against the original path on synthetic logits and on a separate live vLLM server. These checks are outside the timed workloads. The original V4.6 run passed 640 synthetic cases and 152 live layer × rank × batch-size checks.

### Resume and read results

The six-arm matrix can take more than one four-hour allocation. Re-run the same command with the same `--run` directory and inputs in a new allocation. Completed units are hash-checked and skipped. An interrupted unit restarts with a fresh server and fresh warmup. The report flags pairs measured across allocations. It also reports same-allocation deltas separately.

```bash
bash run.sh plan --suite full
bash run.sh status --run "$SCRATCH/cwh_runs/v46-full-r1"
bash run.sh report --run "$SCRATCH/cwh_runs/v46-full-r1"
PYTHONPATH=.:tools python3 -m unittest discover -s tests -v
```

The report writes `summary/report.json` and `summary/units.csv`. It includes output throughput, p50/p95 TTFT and TPOT, QA accuracy, paired QA changes, and sample standard deviations across repeats. One-output-token runs report TTFT and leave TPOT empty. The separate CUDA check logs isolated routing timings.

### Test another vLLM server with the same workload

The clients also work with an already-running vLLM server. Give all servers the same model, data, hardware, runtime settings, seed, and warmup. Compare each integrated server with a fresh Native server on the same allocation. Start each timed workload on a fresh server. This example runs the short benchmark against port 8000.

```bash
python3 tools/benchmark_stream.py --base-url http://127.0.0.1:8000 \
  --workload /path/to/test_short.jsonl --mode integrated --concurrency 16 \
  --output-tokens 256 --repeat 0 --warmup 32 --warmup-rounds 8 \
  --warmup-tokens 256 --warmup-ragged --output-prefix runs/integrated/short

python3 tools/evaluate_openbookqa.py --base-url http://127.0.0.1:8000 \
  --dataset /path/to/validation.jsonl --mode integrated --workers 1 \
  --output-prefix runs/integrated/quality
```

For the long benchmark, use `test_long.jsonl` and a new `--output-prefix`. These clients default to the served model name `qwen3-moe`. Set `--model` if the server uses a different name.

## Files

- `cwh_v4/fused_routing.py`: fused Top-8 and ID mapping.
- `cwh_v4/model.py` and `policies/qwen3_v46.json`: vLLM integration and the fixed policy.
- `tools/compare.py`: the serving comparison.
- `tools/gpu_check_fusion.py` and `tools/live_gate.py`: routing checks and isolated GPU timings.
- `results/`: aggregate experiment results and input fingerprints.

Model weights and benchmark prompts are obtained separately. The released policy has the same layer rules as the archived policy. Its local calibration paths were removed.
