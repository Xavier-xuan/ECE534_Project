# Capacity-aware routing for Qwen3-30B-A3B

This experiment compares our implementation of Expanded Drop (Local ED) with global expert nominations and two ways to preserve important routes. It uses Qwen3-30B-A3B on one Perlmutter node with four A100 80 GB GPUs, vLLM 0.11.0, BF16 eager execution, TP4/EP4 and a **global batch of 64**. The workload is OpenBookQA validation, 500 questions with one constrained A/B/C/D answer token each.

## Four-GPU results

Job `62384642` ran all eight configurations on the same node. Speedups use the Local ED row at the same capacity factor γ.

| Policy | γ | Questions/s | First-pass accuracy | Speedup vs. Local ED |
| --- | ---: | ---: | ---: | ---: |
| Native vLLM top-8 | — | 354.3 | 85.6% | — |
| Native vLLM top-4 | — | 434.5 | 69.2% | — |
| Local ED | 1 | 110.5 | 76.8% | 1.00× |
| GED, original top-4 priority | 1 | 229.4 | 65.6% | 2.08× |
| GED, original top-4 + final-token protection | 1 | 141.3 | 72.6% | 1.28× |
| Local ED | 1.5 | 71.8 | 83.6% | 1.00× |
| GED, original top-4 priority | 1.5 | **273.3** | **79.4%** | **3.81×** |
| GED, original top-4 + final-token protection | 1.5 | 90.0 | 81.4% | 1.25× |

Top-4 priority at γ=1.5 was the fastest GED above 70% accuracy in all five repeats (79.4–80.8%). It answered 21 fewer questions than Local ED on the first pass. It executed 3.41 expert calls per observed token versus 6.94 for Local ED, so this comparison includes differences in both routing and expert work. Native top-8 had higher throughput and accuracy on this workload. These are validation measurements from one allocation. [Raw timings and predictions](vllm/evidence/paired-62384642/validation/) · [Comparison table](vllm/evidence/paired-62384642/comparison.csv)

Throughput is 2,500 question instances divided by the total time of all 40 synchronous generation calls (8 batches × 5 repeats). The first batch has five extra untimed warmups. Model loading and the subsequent instrumented replay are excluded. `qps_all_timed` uses this definition. `qps_batch_medians` uses the median for each batch and is included to show sensitivity to slow calls.

## Verify the results on a laptop

From the repository root, use Python 3.10 or later. The report reads archived predictions and timings and verifies source and configuration fingerprints. This command needs only the Python standard library.

```bash
cd capacity_aware/vllm
python scripts/sweep.py report --out evidence --paired-job 62384642 --gammas 1 1.5 --policies local_ed top4_ed top4_final_ed
```

## Repeat the experiment on Perlmutter

Start in `capacity_aware/vllm`. On the login node, use a separate vLLM environment for the capacity-aware plugin. If the experiment environment and pinned checkpoint already exist in scratch, only the editable plugin install is needed. The installer registers the plugin with vLLM and the runner selects it through `VLLM_PLUGINS`.

```bash
module load pytorch/2.8.0
export VLLM_ENV="$SCRATCH/venvs/obqa-engines/vllm-0.11.0"
# For a fresh environment:
if [[ ! -x "$VLLM_ENV/bin/python" ]]; then
  python -m venv "$VLLM_ENV"
  "$VLLM_ENV/bin/python" -m pip install 'vllm==0.11.0' 'transformers==4.56.2' --extra-index-url https://download.pytorch.org/whl/cu128
fi
"$VLLM_ENV/bin/python" -m pip install --no-deps -e ./runtime

rev=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
export HF_HOME="$SCRATCH/hf-capacity-qwen3"
export MODEL_SNAPSHOT="$HF_HOME/hub/models--Qwen--Qwen3-30B-A3B/snapshots/$rev"
# First download only, on a node with network access:
"$VLLM_ENV/bin/hf" download Qwen/Qwen3-30B-A3B --revision "$rev"
```

Inside a one-node interactive allocation with four A100 80 GB GPUs, run the same eight cases. Both native controls are included automatically.

```bash
bash run.sh run --paired-job "$SLURM_JOB_ID" --gammas 1 1.5 --policies local_ed top4_ed top4_final_ed
```

The output directory is `$SCRATCH/capacity-qwen3/results/ged_gamma_validation/paired-$SLURM_JOB_ID`. Use `bash run.sh plan` to inspect the broader seven-γ matrix. The historical 19 validation records used by that planner are under [archive](vllm/archive/). The paired mode measures all selected configurations in the specified allocation.

## Where to read the implementation

| Component | Implementation |
| --- | --- |
| PyTorch reference engine, Local ED, unrestricted Global ED, budgeted and expert-packed variants | [Reference code and commands](reference/README.md) |
| vLLM plugin registration, policy selection and expert execution | [Plugin](vllm/runtime/vllm_global_drop/plugin.py), [model adapter](vllm/runtime/vllm_global_drop/model.py) |
| Local and unrestricted expansion | [Capacity-based routing](vllm/runtime/vllm_global_drop/routing.py) |
| One nomination per destination GPU and its local-only control | [Rank-based routing](vllm/runtime/vllm_global_drop/rank_route.py) |
| Top-4 priority, prompt-final top-8 preservation, combined policy | [Protected routing](vllm/runtime/vllm_global_drop/protected_route.py), [Triton kernels](vllm/runtime/vllm_global_drop/protected_kernel.py) |
| Benchmark protocol, per-rank replay and aggregation | [Evaluation](vllm/scripts/run_obqa.py), [worker measurements](vllm/runtime/vllm_global_drop/worker_probe.py), [sweep](vllm/scripts/sweep.py) |

Local ED permits remote experts already present in the original top-8 and limits *additional* candidates to the source GPU. The comparison of `rank_local_ed` with `rank_ed` uses the same nomination machinery and changes the locality of the additional candidates. The eight-case table above measures the protected policies against Local ED and native controls.

The routing baseline follows [Capacity-Aware Inference](https://arxiv.org/abs/2503.05066). The checkpoint is [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B). The tokenized validation manifest derives from the [OpenBookQA Main split](https://github.com/allenai/OpenBookQA) (Mihaylov et al., EMNLP 2018).
