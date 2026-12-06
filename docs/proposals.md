# Next steps (based on baseline data, draft)

## What the baseline shows
1. **With real routing (ShareGPT), imbalance has little effect on throughput**: headroom at 4 / 8 / 12 / 16 GPUs is
   1.013 / 0.998 / 1.013 / 1.012. Artificially injected skew (zipf_1.0–1.5) loses 5–12% across GPU counts,
   with the largest loss (12%) at 16 GPUs with zipf_1.5.
   - Decode accounts for 97% of steps and is memory-bandwidth-bound: every rank reads the weights of almost all local experts
     at every step, and the number of tokens matters little.
   - Prefill is compute-bound and is affected by imbalance (4 GPUs, zipf_1.0: prefill step +13%);
     the cost shows up as waiting in each layer's reduce-scatter.
2. **Across nodes, all-gather / reduce-scatter takes about 50% (8 GPUs) to 60–66% (16 GPUs) of each step**
   (11–17% at 4 GPUs), much more than the effect of imbalance. Per-GPU throughput drops to 46% from 4 to 16 GPUs.
3. **The kernels themselves are inefficient**: Triton fused_moe reaches only about 36% of BF16 peak with balanced routing and large M;
   under EP, `silu_and_mul` computes over all gathered M × topk rows (3/4 wasted at EP4, 15/16 at EP16),
   and prefill MoE glue grows from 61 ms at 4 GPUs to 205 ms at 16 GPUs, more than the expert GEMM itself (146 ms).

So "eliminating imbalance" by itself can at most recover the headroom (about 0–1% for real routing, 5–9% for strong skew). To raise throughput noticeably,
imbalance has to be addressed together with communication and kernel efficiency. The main line of work is rewriting the core MoE kernel (P4),
so that the slowest rank can still finish efficiently when the load is skewed.

## Proposals (ordered by strength of evidence / implementation cost)
As requested by the project owner, only kernel rewrites are in scope and token scheduling is left unchanged: P2 (splitting hot experts across GPUs along the intermediate dimension, i.e. survey §3 G1) has been removed;
P3 is communication work and is deferred for now. For the relationship to existing work, see `docs/optimizations.md`.


### P1. Under EP, MoE glue processes only local rows (cheap, certain gain) — implemented, see `docs/optimizations.md`
Fuse SiLU-and-mul into the epilogue of the first GEMM, or have the activation kernel use `sorted_token_ids`
to process only local rows. Expected: prefill step about −7% at 4 GPUs, about −12% at 8 GPUs, about −15% at 16 GPUs
(most of the glue's 61 / 112 / 205 ms can be saved).
This does not target imbalance specifically, but it gives a stronger baseline for later work.

### P3. Communication: replace all-gather / reduce-scatter with a deduplicated all-to-all, and overlap it with the expert GEMM (largest gain at scale)
At EP16 with top-8, a token on average uses only about 6 of the 16 ranks, so all-to-all can transfer about 60% less data.
Use NVLink within a node and Slingshot across nodes, with hierarchical dispatch. Imbalance makes hot ranks receive more tokens.
References: Flux (AG+GEMM / GEMM+RS on SM80), FlashMoE (SM70+, Slingshot).

### P4. fused_moe for large M: persistent kernel + skew-aware tile scheduling — first version implemented (persistent, iterates only over this GPU's non-empty tiles, i.e. survey §3 G2(a)), see `docs/optimizations.md`
It reaches only 36% of peak with balanced routing; under skew, the tiles of hot experts form a tail. Use a persistent grid,
sort by tile count with LPT, and interleave large and small tiles (see Static Batching). Prefill benefits under both balanced and skewed routing.

## Measurements to add first
(For a comparison of our workload with related work, see `docs/survey.md` Section 4, "How our workload compares with related work")
- Measure latency (TTFT/TPOT) with rate-based (Poisson) arrivals: currently we only measure saturated throughput (rate=inf), while serving papers
  (CRAFT, UltraEP, Sem-MoE, ExpertPlex) all report latency under Poisson arrivals.
- Re-measure natural routing on a more domain-concentrated dataset (e.g. code, math): first record routing only on 4 GPUs and compute κ (about 0.25 node-hours,
  to run once the pause is lifted; on ShareGPT, real-routing κ=1.56, prefill 1.55, decode 1.60, per layer 1.26–2.12). ShareGPT is general conversation,
  and Qwen3 was trained with global-batch load balancing, so real skew may be underestimated.
- After switching the kernel microbench to the modular path (implemented, `--path modular`), re-measure the share of glue and GEMM at EP8/16.
