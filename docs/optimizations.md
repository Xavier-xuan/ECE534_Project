# Optimization Implementation and Validation

Code: vLLM branch `src/vllm` (`moe-imbalance`, based on v0.32.0, patch `patches/vllm/moe-imbalance.patch`).
All switches are environment variables, so the same install can run both the baseline and the optimized version.

Constraints: deployment uses the official default DEP, and all other parameters use framework defaults; token routing, assignment, and cross-GPU dispatch/combine are left unchanged;
only how the kernel computes the work assigned to it is changed.

## 4-GPU conclusions (2026-10-30)
- **End-to-end** (1 run × 800 requests per point, default parameters): the rewrite is 1.8% (natural) / 1.5% (zipf_1.5) faster than vLLM,
  and 8.8% / 7.8% faster than SGLang; TTFT drops 4–7%, TPOT is essentially unchanged.
- **Kernel level** (interleaved A/B, one MoE layer on the slowest GPU): 4-GPU prefill 1.05–1.07×, decode uses the original kernel (1.00×).
- **Why the gain at 4 GPUs is small**: most time is in decode, and at 4-GPU decode MoE is already close to the HBM bandwidth limit
  (GEMM1 0.83, GEMM2 0.70); under real routing, imbalance itself only causes about 1% loss; MoE in prefill is only about one tenth of total time.
- **Remaining headroom**: decode GEMM2 (about +0.5–1%) and rewriting the prefill GEMM in CUTLASS (about +1–3%, large effort); neither has been done.
- **The gain is larger with more GPUs**: end-to-end +5.2% vs vLLM at 8 GPUs and +10.9% at 16 GPUs, 1.34× / 2.17× vs SGLang (natural, see "End-to-end").

## 8–16 GPUs (kernel level, 2026-10-30)
Sizes the MoE kernel sees under default parameters: prefill 2048 tokens per GPU (16384 after gathering at 8 GPUs, 32768 at 16 GPUs); decode has about
150 (8 GPUs) / 176 (16 GPUs) concurrent requests per GPU (limited by KV capacity), about 1200 / 2800 tokens after gathering.

Full rewrite (including decode activation fusion, enabled when there are ≤16 local experts) vs vLLM, dedicated A100-SXM4, interleaved A/B, one MoE layer on the slowest GPU
(`slurm/ab_kernel_compare.sbatch`, job 60567757):

| Scenario | natural | zipf_1.5 |
|---|---|---|
| 4-GPU decode (416) | 1.00× | 1.00× |
| 4-GPU prefill (8192) | 1.14× | 1.11× |
| 8-GPU decode (1200) | 1.16× | 1.16× |
| 8-GPU prefill (16384) | 1.30× | 1.23× |
| 16-GPU decode (2816) | 1.08× | 1.08× |
| 16-GPU prefill (32768) | 1.56× | 1.32× |

Outputs are bitwise identical to the original at all sizes. 16-GPU decode has the smallest gain and is the next thing to look at.

12 GPUs (idle A100-PCIE on login24, interleaved A/B, `results/kernel_login/scale.log`): decode (1956 tokens,
about 163 requests per GPU, extrapolated from KV capacity at 8/16 GPUs) natural 1.19×, zipf_1.5 1.17×; prefill (24576) 1.44× / 1.28×.

### Three-framework comparison (8–16 GPUs, login24, sum of kernel times for one MoE layer on the slowest GPU, fastest of 50 runs)
SGLang at 12 GPUs uses its default deployment: 128 experts plus 4 redundant slots, 11 per GPU; by default it does no expert remapping,
the redundant slots receive no tokens, and the last GPU has only 7 real experts. Data: `results/kernel_login/scale_{vllm,rewritten,sglang}.csv`.

| Scenario | Routing | Slowest-GPU load / mean | vLLM | SGLang | Rewritten | vs vLLM | vs SGLang |
|---|---|---|---|---|---|---|---|
| 8-GPU decode (1200) | natural | 1.16× | 359 µs | 402 µs | 335 µs | 1.07× | 1.20× |
| | zipf_1.5 | 1.79× | 529 µs | 496 µs | 430 µs | 1.23× | 1.15× |
| 12-GPU decode (1956) | natural | 1.36× | 474 µs | 467 µs | 351 µs | 1.35× | 1.33× |
| | zipf_1.5 | 2.48× | 594 µs | 630 µs | 514 µs | 1.16× | 1.23× |
| 12-GPU prefill (24576) | natural | 1.38× | 3277 µs | 4750 µs | 2058 µs | 1.59× | 2.31× |
| | zipf_1.5 | 2.51× | 3555 µs | 5050 µs | 2674 µs | 1.33× | 1.89× |
| 16-GPU decode (2816) | natural | 1.68× | 319 µs | 428 µs | 233 µs | 1.37× | 1.83× |
| | zipf_1.5 | 3.22× | 439 µs | 573 µs | 348 µs | 1.26× | 1.65× |

The sum of kernel times excludes launch gaps between kernels; decode runs under CUDA graphs in serving and has no such gaps, so decode is closer to this column.
The interleaved A/B above is per-call wall-clock time including gaps, which is why 16-GPU decode shows only 1.08×.
SGLang's glue (sorting, etc.) at prefill sizes is about 1.1 ms, which is the main reason it is slower than vLLM.

## Kernel changes
| Switch | File | Description |
|---|---|---|
| `MOE_EP_LOCAL_ACTIVATION=1` | `fused_moe/ep_local_activation.py` | SiLU-and-mul only computes rows for this GPU's experts (the second GEMM only reads these rows). SGLang already has a similar row filter |
| `MOE_EP_LOCAL_ALIGN=1` | `fused_moe/ep_local_align.py` | Token sorting (moe_align_block_size) changed from a single thread block to a multi-thread-block Triton implementation |
| `MOE_EP_PERSISTENT_GEMM=1` | `fused_moe/ep_persistent_moe.py` | Expert GEMM changed to a persistent kernel: a fixed number of thread blocks (= number of SMs) loops over the tiles that actually have work, instead of launching thread blocks for all gathered tokens; tile computation is the same as vLLM's original kernel |

All three fall back to the original kernel when the token count (number of top-k slots) is below 16384 (decode), because the original kernel is as fast or faster there.

Correctness: with all three enabled, the full layer output is bitwise identical to the original (EP 4/12/16, M from 416 to 32768, balanced/uniform/zipf_1.5;
eager and CUDA graph).

## Kernel-level results (single A100-PCIE-40GB, login node, one MoE layer on the slowest GPU)
Shared GPU; timing takes the fastest of 50 runs (`bench/moe_kernel_analysis.py`); two repeated rounds differ by <0.5%.
Data: `results/kernel_login/`.

| Scenario | Routing | Slowest-GPU load / mean | vLLM | SGLang | Rewritten | vs vLLM | vs SGLang |
|---|---|---|---|---|---|---|---|
| 16-GPU prefill (32768 tokens) | balanced | 1.00× | 2490 µs | 4179 µs | 1189 µs | 2.09× | 3.52× |
| | natural | 1.67× | 3197 µs | 4940 µs | 1868 µs | 1.71× | 2.64× |
| | zipf_1.0 | 2.39× | 3845 µs | 5632 µs | 2747 µs | 1.40× | 2.05× |
| | zipf_1.5 | 3.24× | 4906 µs | 6451 µs | 3454 µs | 1.42× | 1.87× |
| 4-GPU prefill (8192 tokens) | balanced | 1.00× | 1333 µs | 2720 µs | 1242 µs | 1.07× | 2.19× |
| | natural | 1.07× | 1487 µs | 1944 µs | 1453 µs | 1.02× | 1.34× |
| | zipf_1.0 | 1.20× | 1682 µs | 2285 µs | 1477 µs | 1.14× | 1.55× |
| | zipf_1.5 | 1.42× | 1965 µs | 2352 µs | 1704 µs | 1.15× | 1.38× |
| 4-GPU decode (416 tokens) | all | 1.0–1.44× | 275–295 µs | 365–420 µs | same as vLLM | 1.00× | 1.28–1.42× |
| 16-GPU decode (1664 tokens) | all | 1.0–3.23× | 192–284 µs | 255–356 µs | same as vLLM | 1.00× | 1.18–1.32× |

The SGLang column is its own Triton fused_moe (`bench/sglang_kernel_analysis.py`, same routing, seed, and slowest GPU;
ids of non-local experts are first mapped to -1, consistent with its standard dispatcher), with the default kernel config.
The working set is much larger than the A100's 40 MB L2 (16-GPU local weights 75 MB, prefill activations 128 MB; 4-GPU decode weights 302 MB),
so L2 hits across repeated calls have little effect.

Decode (4 GPUs 416 tokens, 16 GPUs 1664 tokens) uses the original kernel and is unchanged.

Breakdown on the slowest GPU at 16 GPUs, zipf_1.5 (original → rewritten): sorting 208 → 30 µs, GEMM1 1941 → 1771 µs,
activation 870 → 178 µs, GEMM2 1235 → 1062 µs, sum 264 → 264 µs.

## Kernel-level re-measurement (2026-10-29)
**Dedicated GPU (A100-SXM4-40GB, `slurm/kernel_analysis.sbatch`, `results/kernel_dedicated/`)**: the three versions are measured one after another
on the same GPU, taking the fastest of 10 runs per point. Rewritten vs vLLM: 16-GPU prefill 1.17–1.70×, 8 GPUs 1.40–1.64×, 12 GPUs 1.36–1.93×;
vs SGLang 1.28–2.98× (prefill). But the 16-GPU decode size (1664 tokens), which runs the same original code, also differed by
13–16% under skewed routing, showing that "measure one version fully, then the other" is affected by GPU temperature/frequency drift, so individual cells are not reliable.

**Interleaved A/B (`bench/ab_kernel_compare.py`)**: the original and rewritten versions alternate each round within the same process, and the median of per-round ratios is taken,
so drift affects both sides equally. Results on the login GPU (fully occupied by others at the time; absolute times unreliable, ratios reliable):

| Scenario | balanced | natural | zipf_1.0 | zipf_1.5 |
|---|---|---|---|---|
| 16-GPU prefill (32768 tokens) | 1.79× | 1.54× | 1.38× | 1.29× |
| 4-GPU prefill (8192 tokens) | 1.04× | 1.04× | 1.05× | 1.04× |
| 16-GPU decode (1664 tokens, original code) | 1.00× | 1.00× | 1.00× | 1.00× |

All later kernel-level comparisons use interleaved A/B.

## Activation fusion at decode sizes (`MOE_EP_FUSED_DECODE_ACTIVATION=1`, off by default)
At decode, the GEMM is memory-bandwidth bound and the second `tl.dot` adds no time, so only at decode sizes (top-k slots < 16384)
is SiLU-and-mul moved into the epilogue of the gate-up GEMM. Output is bitwise identical. Interleaved A/B (login20, one MoE layer on the slowest GPU):

| Scenario | balanced | natural | zipf_1.5 |
|---|---|---|---|
| 4-GPU decode (416 tokens) | 0.95× | 1.01× | 0.96× |
| 16-GPU decode (1664 tokens) | 1.19× | 1.25× | 1.18× |

No gain at 4 GPUs (GEMM1 is already near the bandwidth limit; at 4-GPU decode GEMM1 reaches 0.83 and GEMM2 0.70 of HBM bandwidth),
but a gain at 16 GPUs (8 experts per GPU, few tiles, the GPU is not saturated). Kept for later use at 8–16 GPUs.

## Tried and abandoned
- **Larger tiles** (128×256, etc.): the slowest GPU's GEMM is unchanged (about 2.9 ms); tile size is not the bottleneck.
- **Adding `flatten` to the persistent loop** (to overlap the next tile's loads with the current tile's writeback): interleaved A/B 0.98–0.99×, no benefit.
- **Fusing SiLU-and-mul into the first GEMM**: two `tl.dot` per step (gate, up) is 100–700 µs slower than unfused,
  more than the activation time saved; concatenating gate/up into a single `tl.dot` is slower and gives incorrect results. Not worthwhile with Triton on A100.

## Relation to prior work (numbering follows the summary table in `docs/survey.md`)
- **Existing**: persistent grouped GEMM (#25 PyTorch blog, training, no EP; #27 ExpertPlex, SGLang, H800,
  replaces DeepEP all-to-all with one-sided push/pull), per-expert tiling choices (#23 Static Batching, H800/H20),
  load-dependent kernel selection (#30 EPS-MoE, vLLM, TP), SplitK and tile ordering for vLLM fused_moe (#31, single-GPU decode),
  fusing gate+up with Triton on A100 (#28 TritonMoE, single GPU, no EP; on Qwen2-MoE with α=2.0 it is actually 0.70×,
  consistent with our result that fused activation is slower). So persistent scheduling itself is not new.
- **Related but different**: #26 MonoMoE replaces vLLM's all-gather / reduce-scatter with its own dispatch/combine,
  uses TP end-to-end, and does not analyze the waste under all-gather-style EP; #10 Libra uses AllGather dispatch in SGLang,
  but works on system-level replication and token splitting, not kernels.
- **Our contribution**: under all-gather-style EP (vLLM's default `allgather_reducescatter` on A100, SGLang's
  `--moe-a2a-backend none`), each GPU receives tokens from all GPUs but computes only about 1/P locally. vLLM 0.32 already
  drops non-local slots during alignment, and `moe_sum` also skips them; the remaining waste is that the GEMM grid is launched over the gathered token count,
  `silu_and_mul` processes all rows, and `moe_align` uses only one thread block. We launch the grid and handle the glue according to the actual local work,
  on A100, inside both vLLM and SGLang, with controllable imbalance, comparing against both. We found no prior work doing this
  (survey §4: no work compares against both vLLM and SGLang; only Libra and this project use all-gather dispatch).
  The novelty is mostly engineering.

## Baseline parameter settings
Both baselines use framework default parameters, including the default fused_moe kernel config; this follows common practice in the field (survey §4: of 38 papers,
none sweeps the baseline's serving parameters; most use defaults or do not say). Reviewers may ask whether vLLM fused_moe used a tuned
config: the strictest kernel comparison is #26 MonoMoE, which uses vLLM's shape-tuned configs with both sides under CUDA graphs.
The EP configs this project tuned earlier are still in `configs/fused_moe/` (disabled by default); if needed, a "vLLM with tuned configs" set
can be added as a supplementary comparison, at the project owner's discretion.

## Upper bound
With token scheduling unchanged, the compute on the slowest GPU is fixed (3.24× the mean at 16 GPUs, zipf_1.5). The kernel can only make it
faster per unit of work: for a dense GEMM of the same size, cuBLAS reaches about 0.67 of peak on this GPU; the rewritten GEMM1 reaches about 0.60,
GEMM2 about 0.50. The remaining headroom is mainly in GEMM2 and the sum (already at the memory-bandwidth limit, so only fusion can help).

## End-to-end
`slurm/compare_sweep.sbatch`: runs the vLLM baseline, vLLM + rewritten kernels (`optimized`), and the
SGLang baseline in the same job, summarized with `python bench/compare_summary.py`.
- Metrics: output throughput, plus median TTFT and TPOT (already recorded by `vllm bench serve`). With request rate=inf,
  TTFT is mostly queueing time and reflects prefill processing speed; TPOT reflects the time of one decode step at full batch.
  The kernel changes mainly affect prefill (decode uses the original kernel), so TTFT is expected to drop and TPOT to stay essentially unchanged.
- Accuracy (GSM8K, `slurm/validate_optimizations.sh`) will be measured after all optimizations are done (project owner's decision);
  the kernel changes themselves have been verified to produce bitwise-identical output to the original.

### 4 GPUs (1 node interactive, 1 run × 800 requests per point, `results/compare/`)
| Routing | vLLM | SGLang | Rewritten | vs vLLM | vs SGLang | Median TTFT (vLLM/SGLang/rewritten) | Median TPOT |
|---|---|---|---|---|---|---|---|
| natural | 6924 tok/s | 6481 | 7051 | 1.018× | 1.088× | 8.6 / 26.8 / 8.0 s | 73.3 / 40.0 / 72.5 ms |
| zipf_1.5 | 6413 | 6040 | 6513 | 1.015× | 1.078× | 9.5 / 28.8 / 9.1 s | 79.9 / 44.1 / 77.1 ms |

The vLLM and rewritten numbers in the natural row were re-measured on the same node on 2026-10-30 (two vLLM runs gave 6926 and 6924 tok/s);
the rest are from a single job on 2026-10-29.

- The 10-29 rewritten natural run was invalid (re-measured): the compile cache was empty on the new node, and some of the new kernels were JIT-compiled only during the actual measurement;
  while compiling, the other ranks waited, and median TTFT rose from 8.5 s to 271 s (TPOT was normal). There were two causes, both fixed:
  (1) the token count changes every step and Triton's value specialization caused repeated recompilation; `do_not_specialize` was added for these parameters;
  (2) the sorting `_scan_kernel` used a 2D [1024, experts] comparison, and compiling that single kernel took ~305 s;
  after changing it to loop over experts it takes ~3 s (output unchanged, all 405 cases match vLLM's original kernel element by element).
- The 4-GPU prefill kernel is only ~5% faster, so end-to-end is only +1.5%; the gain grows with more GPUs (16-GPU prefill kernel 1.3–1.9×).
- SGLang's much lower TPOT and much higher TTFT come from the two frameworks' different default scheduling; vLLM has higher total throughput.

### 8 and 16 GPUs (regular, natural, 1 run × 200×(number of GPUs) requests per point, 2026-10-30)
Jobs 60586400 (8 GPUs, 2 nodes, 10.4 min) and 60588479 (16 GPUs, 4 nodes, 11.0 min); vLLM and the rewrite ran in the same job.

SGLang: jobs 60650529 (8 GPUs, 6.5 min) and 60650531 (16 GPUs, 6.8 min), 2026-11-01, a different allocation (different nodes), same parameters and data.

| GPUs | vLLM | SGLang | Rewritten | vs vLLM | vs SGLang | Median TTFT (vLLM/SGLang/rewritten) | Median TPOT |
|---|---|---|---|---|---|---|---|
| 4 | 6924 tok/s | 6481 | 7051 | 1.018× | 1.088× | 8.6 / 26.8 / 8.0 s | 73.3 / 40.0 / 72.5 ms |
| 8 | 11978 | 9412 | 12602 | 1.052× | 1.339× | 13.7 / 17.8 / 12.4 s | 95.2 / 84.1 / 91.4 ms |
| 16 | 18105 | 9247 | 20086 | 1.109× | 2.172× | 22.6 / 40.2 / 18.6 s | 125.6 / 168.3 / 115.1 ms |

- The gain grows with more GPUs, consistent with the kernel level: with more GPUs there are more gathered tokens, so the original kernel wastes more by launching thread blocks and doing glue over all tokens.
- Both TTFT and TPOT drop: at 8 and 16 GPUs decode has ≤16 local experts, so decode activation fusion is enabled and TPOT also drops (not enabled at 4 GPUs).
- SGLang's throughput does not increase from 8 to 16 GPUs because its default parameters change with GPU count: chunked_prefill_size is split evenly across DP ranks (4/8/16 GPUs give
  1024/512/256 per GPU), and mem_fraction_static decreases with TP size (0.76/0.70/0.58), giving less KV and more fragmented prefill. Not tuned, per the constraints.
- No 12-GPU end-to-end run (project owner's decision); zipf routing end-to-end exists only at 4 GPUs.
- Compile cache: `slurm/compile_cache.sh` extracts the previous cache to `/tmp` on each node at job start and saves it back to
  `cache/compile_cache.tar` at the end, so each new node does not compile from scratch (vLLM's first startup takes about 2.5 minutes).
