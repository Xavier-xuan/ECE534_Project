# Baseline: Qwen3-30B-A3B, expert load imbalance (vLLM 0.32, A100-40GB)

## Overview (all GPU counts use `NCCL_GRAPH_REGISTER=0`; 3 runs per cell, CV ≤ 3.5%)
Output tok/s and headroom = throughput(balanced) / throughput(that routing):

| | 4 GPUs | 8 GPUs | 12 GPUs | 16 GPUs |
|---|---|---|---|---|
| balanced (tok/s) | 9,158 | 12,381 | 15,092 | 16,970 |
| Per-GPU tok/s (relative to 4 GPUs) | 2,290 (100%) | 1,548 (68%) | 1,258 (55%) | 1,061 (46%) |
| natural | 1.013 | 0.998 | 1.013 | 1.012 |
| zipf_0.5 | 1.051 | 1.034 | 1.033 | 1.034 |
| zipf_1.0 | 1.076 | 1.085 | 1.051 | 1.071 |
| zipf_1.5 | 1.066 | 1.089 | 1.084 | 1.124 |
| Rank-level inflation for natural | 1.12 | 1.26 | 1.47 | 1.50 |

Conclusions:
1. With real routing (ShareGPT), imbalance causes only about 0–1% throughput loss at 4–16 GPUs, even though rank-level
   inflation grows from 1.12 to 1.50.
2. With strong artificially injected skew (zipf_1.0–1.5, inflation up to 2.6x), the loss is 5–12%. The largest is 12%, at 16 GPUs with zipf_1.5.
3. Throughput is limited by inter-node communication: going from 1 node to 4 nodes, per-GPU throughput drops to 46%.
4. Reason: decode accounts for 97% of steps and is memory-bandwidth-bound (every rank reads the weights of almost all local experts at every step,
   largely independent of the number of tokens); across nodes, the per-layer all-gather / reduce-scatter takes about half of the step.
   So the share of MoE compute in step time bounds the loss that imbalance can cause.

## Fixed configuration (controlled variables)
- Hardware: Perlmutter `gpu&hbm40g`, 4×A100-SXM4-40GB per node (NV4 between each pair), driver 580.
- Framework: **vLLM 0.32.0** (4 GPUs, natural routing, same-node comparison: vLLM 8,966 vs SGLang 0.5.22 7,189 output tok/s;
  on 40GB, SGLang can only keep about 145K KV tokens/rank to avoid OOM, so a batch of 104 does not fit).
- Parallelism: DP-attention × N + EP × N, all-gather / reduce-scatter dispatch (vLLM default on A100).
- Per-rank batch: `max-num-seqs=104`, `max-num-batched-tokens=8192`
  (2048 / 8192 / 16384 → 8,039 / 9,007 / 8,848 output tok/s).
- Workload: ShareGPT text truncated to 1024 input tokens, 512 output tokens (ignore_eos), request-rate=inf,
  number of prompts = 500 × number of GPUs.
- fused_moe configuration: EP-aware tuning (`bench/tune_moe_ep.py`, see below).

## Does the imbalance injection take effect (4 GPUs, 256 prompts)
| Routing | Rank-level MoE inflation (Σmax/Σmean) | IR p99 | Hottest expert / mean |
|---|---|---|---|
| balanced | 1.000 | 1.09 | 1.0 |
| natural | 1.124 | 1.34 | 3.7 |
| zipf_1.0 | 1.349 | 1.81 | 13.4 |

Recorder check: the number of tokens recorded per layer = 256 × 1535, exactly matching the ground truth (padding excluded);
the records from all 4 ranks are identical (they record the global view after all-gather).

## Results

### End-to-end, 4 GPUs (3 runs, `results/e2e/vllm/ngpu4/`)
| Routing | output tok/s | CV | TPOT p50 | ITL p50 | Rank-level inflation (decode / prefill) | headroom |
|---|---|---|---|---|---|---|
| balanced | 9,103 | 1.2% | 42.1 ms | 32.5 ms | 1.04 / 1.00 | 1.000 |
| natural | 9,087 | 0.7% | 42.4 ms | 32.6 ms | 1.12 / 1.12 | 1.002 |
| zipf_0.5 | 8,799 | 0.3% | 44.1 ms | | 1.14 / 1.14 | 1.035 |
| zipf_1.0 | 8,642 | 0.1% | 44.6 ms | 34.0 ms | 1.35 / 1.35 | 1.053 |
| zipf_1.5 | 8,421 | 2.0% | 45.0 ms | | | 1.081 |

headroom = throughput(balanced) / throughput(that routing). With the default (untuned) fused_moe configuration, natural runs at 8,961 tok/s;
tuning improves this by about 1.4%.

**At 4 GPUs the cost of imbalance is small**: real routing (natural) shows essentially no loss, and even zipf_1.5 loses only 8%. Reasons:
- Decode accounts for the vast majority of steps (2,503 / 2,576), and decode MoE is memory-bandwidth-bound
  (M≈416); every rank uses almost all 32 local experts at every step (31.1 on average for natural),
  so every rank reads the same amount of weights, and the number of tokens matters little.
- Prefill is compute-bound and is affected by imbalance, but there are few prefill steps.

### End-to-end, 8 GPUs (2 nodes, `NCCL_GRAPH_REGISTER=0`)
| Routing | output tok/s | CV | TPOT p50 | Rank-level inflation | headroom |
|---|---|---|---|---|---|
| balanced | 12,381 | 1.2% | 60.2 ms | 1.03 | 1.000 |
| natural | 12,406 | 0.4% | 61.0 ms | 1.26 (p99 1.52) | 0.998 |
| zipf_0.5 | 11,976 | 0.0% | 62.7 ms | | 1.034 |
| zipf_1.0 | 11,413 | 3.5% | 64.4 ms | | 1.085 |
| zipf_1.5 | 11,368 | 0.1% | 65.4 ms | | 1.089 |

8-GPU profile (mean over ranks, ms per step):
| | balanced | natural | zipf_1.0 |
|---|---|---|---|
| prefill step | 716 (NCCL 342) | 729 (NCCL 353) | 789 (NCCL 415) |
| decode step | 41.6 (NCCL 19.2) | 42.3 (NCCL 19.5) | 44.8 (NCCL 20.9) |

**Across nodes, the bottleneck becomes the per-layer all-gather / reduce-scatter**, which takes about half of each step
(at 4 GPUs it is only 17% for prefill and 11% for decode). Per-rank expert compute: prefill is the same as at 4 GPUs;
decode is halved because half as many expert weights need to be read. So the 26% rank-level imbalance of natural routing
is not visible here; the cost of zipf still shows up mainly as NCCL wait time. MoE glue grows from 61 to 113 ms per prefill step,
because the work in `silu_and_mul` is proportional to gathered M × topk (see the issue list below).

### End-to-end, 12 GPUs (3 nodes; with EP12, 8 ranks have 11 experts each and 4 ranks have 10 each)
| Routing | output tok/s | CV | TPOT p50 | Rank-level inflation (decode / prefill) | IR p99 | headroom |
|---|---|---|---|---|---|---|
| balanced | 15,092 | 0.4% | 72.9 ms | 1.06 / 1.03 | 1.10 | 1.000 |
| natural | 14,897 | 0.3% | 74.2 ms | 1.47 / 1.45 | 1.92 | 1.013 |
| zipf_0.5 | 14,615 | 0.8% | 75.0 ms | 1.44 / 1.44 | 1.84 | 1.033 |
| zipf_1.0 | 14,357 | 0.5% | 78.6 ms | 2.19 / 2.19 | 3.32 | 1.051 |
| zipf_1.5 | 13,926 | 0.6% | 81.4 ms | 2.59 / 2.59 | 4.19 | 1.084 |

Even when the busiest rank receives on average 2.6x the tokens per layer, the end-to-end loss is only 8%. In this configuration, the cost of imbalance
is bounded by the share of MoE compute in step time (inter-node communication takes the largest share). Also, natural and zipf_0.5 have similar mean
inflation (1.47 vs 1.44), yet their losses differ by 2 percentage points: mean inflation alone is not enough to predict the cost;
how the skew is distributed across layers and steps also matters.

### End-to-end, 16 GPUs (4 nodes)
| Routing | output tok/s | CV | TPOT p50 | Rank-level inflation | IR p99 | headroom |
|---|---|---|---|---|---|---|
| balanced | 16,970 | 1.1% | 86.5 ms | 1.03 / 1.00 | 1.06 | 1.000 |
| natural | 16,763 | 1.4% | 88.9 ms | 1.50 / 1.52 | 1.92 | 1.012 |
| zipf_0.5 | 16,410 | 1.8% | 91.1 ms | 1.58 | 2.22 | 1.034 |
| zipf_1.0 | 15,839 | 1.0% | 94.8 ms | 2.57 | 4.28 | 1.071 |
| zipf_1.5 | 15,102 | 2.4% | 99.8 ms | 3.14 | 5.51 | 1.124 |

(zipf inflation at 8 GPUs: zipf_0.5 1.29, zipf_1.0 1.77, zipf_1.5 2.05)

### Profile: cost of imbalance at each GPU count (mean over ranks, ms per prefill step, NCCL in parentheses)
| | balanced | natural | zipf_1.0 |
|---|---|---|---|
| 4 GPUs | 382 (65) | 375 (75) | 429 (103) |
| 8 GPUs | 707 (338) | 729 (353) | 789 (415) |
| 16 GPUs | 1,160 (690) | 1,236 (746) | 1,373 (881) |

Almost all of the extra time is in NCCL, i.e. waiting for the slowest rank in each layer's reduce-scatter. In the decode profile
window (80 steps), the composition differs between runs and is noisy; the end-to-end data should be taken as authoritative.

### Profile: balanced across GPU counts (mean over ranks, ms per step, `results/profile/ngpu*/balanced/breakdown.json`)
| | 4 GPUs | 8 GPUs | 16 GPUs |
|---|---|---|---|
| prefill step | 382 | 707 | 1,160 |
| &emsp;NCCL (share) | 65 (17%) | 338 (48%) | 690 (60%) |
| &emsp;fused_moe | 134 | 137 | 146 |
| &emsp;MoE glue | 61 | 112 | 205 |
| decode step | 29.7 | 43.9 | 64.7 |
| &emsp;NCCL (share) | 3.2 (11%) | 20.8 (47%) | 43.0 (66%) |
| &emsp;fused_moe | 11.8 | 7.5 | 5.2 |
| &emsp;MoE glue | 1.3 | 2.2 | 3.9 |

- The actual expert compute per rank (fused_moe) is essentially constant for prefill; for decode it decreases as the number of local experts decreases.
- All-gather / reduce-scatter data volume is proportional to the number of gathered tokens (grows linearly with GPU count) and takes 60–66% of the step at 16 GPUs.
- At 16 GPUs, prefill MoE glue (205 ms) already exceeds the expert GEMM itself (146 ms); for the reason, see `silu_and_mul` in the issue list below.

### Projection: the same routing at larger EP (4-GPU per-expert counts regrouped with linear placement)
Rank-level MoE inflation (decode / prefill):

| Routing | EP4 | EP8 | EP12 | EP16 |
|---|---|---|---|---|
| natural | 1.12 / 1.12 | 1.26 / 1.27 | 1.47 / 1.46 | 1.51 / 1.54 |
| zipf_0.5 | 1.14 | 1.29 | 1.45 | 1.58 |
| zipf_1.0 | 1.35 | 1.78 | 2.19 | 2.58 |
| zipf_1.5 | 1.48 | 2.05 | 2.59 | 3.15 |

During decode, the fraction of experts activated per rank is close to 100% at every EP size. However, gathered M for decode grows with GPU count
(4×104 = 416 → 16×104 = 1664), so each local expert receives 52–104 tokens per step and starts to move toward compute-bound.
So the cost of imbalance is expected to grow noticeably at 12–16 GPUs (to be confirmed by measurement).

### Profile, 4 GPUs (`results/profile/ngpu4/`, GPU time per step, ms)
| | balanced | natural | zipf_1.0 |
|---|---|---|---|
| prefill step | 382 | ~375 | 430 (+13%) |
| &emsp;fused_moe (per rank) | 131–137 | 119–143 | 131–146 |
| &emsp;NCCL (per rank) | 60–68 | 64–79 | 90–109 |
| decode step | 29.7 | 29.5 | 31.7 (+7%) |

Time breakdown for balanced:
- prefill: MoE about 51% (fused_moe 35% + glue 16%), NCCL 17%, dense GEMM 14%, attention 13%;
- decode: MoE about 44%, attention 29%, NCCL 11%, dense 9% (GPU busy time is about 91% of ITL).

**The cost of imbalance shows up mainly as NCCL wait time, and it occurs in every layer**. With zipf, each layer's hot experts are on different ranks,
so every rank is the straggler in some layers and waits for others in other layers. fused_moe summed per rank
looks fairly even (max/mean 1.07), but the per-layer waits add up (the zipf_1.0 prefill step is 48 ms longer).

### Kernel level (single GPU, one MoE layer of EP4, tuned configuration, `results/kernel_bench/ep4.csv`)
M = number of tokens after all-gather (about 4×104 = 416 for decode, about 4×8192 = 32768 for prefill).
The table shows the time of the slowest rank and its ratio relative to balanced:

| M | balanced | zipf_0.5 | zipf_1.0 | zipf_1.5 | Efficiency of balanced |
|---|---|---|---|---|---|
| 64 | 260 µs | 1.01 | 0.92 | 0.62 | HBM 75% |
| 512 | 314 µs | 1.00 | 1.08 | 1.06 | HBM 62% |
| 2048 | 480 µs | 1.10 | 1.25 | 1.37 | 26% of peak FLOPs |
| 8192 | 1.41 ms | 1.14 | 1.30 | 1.38 | 35% of peak |
| 16384 | 2.77 ms | 1.10 | 1.25 | 1.34 | 36% of peak |

- **decode (small M)**: memory-bandwidth-bound; time depends on how many local experts' weights must be read, and is largely independent of the number of tokens.
  With heavy skew, fewer experts are activated, so it is actually faster (0.62×).
- **prefill (large M)**: the slowest rank's time grows with its token count, but more slowly than the token count
  (with zipf_1.0 it has 1.43x the mean number of tokens, but its time is only 1.21x the mean). The reason is that for experts with more tokens,
  the GEMM has higher arithmetic intensity.
- **Even with balanced routing, Triton fused_moe reaches only about 36% of BF16 peak**: this is a separate optimization opportunity, independent of imbalance.

## Issues / leads found so far
- vLLM's built-in `benchmark_moe.py --enable-expert-parallel` routes all M tokens to local
  experts; but in an actual DP+EP run, a rank receives the M tokens after all-gather, of which only about 1/EP of the
  (token, slot) pairs are local, and the runtime looks up the configuration by this M. So the official tool tunes for a scenario whose local load is
  EP times higher. Our tuner measures the real call directly.
- vLLM has no existing fused_moe configuration for A100-40GB + EP (the default configuration emits a warning).
- Under EP, MoE glue does wasted work (`experts/triton_moe.py`): vLLM 0.32 already drops
  remote slots in the alignment stage, and `moe_sum` also skips them, but `silu_and_mul` still computes over all `num_tokens × topk`
  rows; at EP4 about 3/4 of these are unwritten rows (15/16 at EP16). For prefill (M=32768), about
  0.9 GB of memory reads/writes is wasted per layer, estimated at about 7% of the prefill step.
- My kernel microbench calls the free function `fused_experts` (which zeroes the entire output and runs activation and sum over all
  rows), so its absolute times are higher than the modular `TritonExperts` path used in serving;
  before optimizing, the microbench needs to be changed to call the modular path.
- Multi-node: NCCL uses the AWS OFI plugin (cxi, 4 NICs). NCCL's
  network buffer registration fails during CUDA graph capture, so `NCCL_GRAPH_REGISTER=0` must be set. The 4-GPU runs were repeated with this setting
  (`results/e2e_graphreg0/`): balanced 9,158 vs 9,103, a difference within noise. The 4-GPU numbers in the overview table come from this rerun.
- SGLang's JIT/allreduce cache is written to `$HOME` by default, and flock is not supported on Perlmutter compute nodes (errno 524);
  all caches must be placed in node-local `/tmp` (see `env.sh`).
