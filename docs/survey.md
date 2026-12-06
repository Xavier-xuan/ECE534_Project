# MoE expert load imbalance: literature survey (for kernel-level optimization on A100)

Survey date: 2026-10-27; on 2026-10-29 added, for each paper, the baseline, whether the baseline was tuned, and the dataset/workload (three columns in the summary table, the per-paper notes, Section 4); 11 new papers have been sorted into categories A–C by mechanism.
This project's setup: Qwen3-30B-A3B (128 experts, top-8, hidden 2048, moe_intermediate 768, 48 layers, BF16), vLLM 0.32 / SGLang 0.5.22, DP-attention + EP, 4–16×A100-40GB (Perlmutter: 4 GPUs per node over NVLink3, Slingshot-11 between nodes, NCCL + AWS OFI plugin). A100 has no DeepEP / DeepGEMM / FA3 / wgmma / TMA; MoE runs on Triton `fused_moe` + NCCL allgather / reduce-scatter.

Notes:
- Every entry was checked by opening the arXiv abstract page, the HTML full text or the repo via WebSearch/WebFetch. All numbers are as reported by the authors and were not reproduced.
- Levels of imbalance: **X** = across GPUs (stragglers between ranks); **G** = across experts within one GPU (tile / padding / wave problems in grouped GEMM); **T** = across time (fluctuation between steps or between layers).
- "Integration difficulty" is my own judgment, for integrating into vLLM/SGLang under this project's setup (A100, allgather/RS EP).
- Items marked **[inference]** are my inference, not a conclusion of the paper.

---

## 1. Summary table

| # | Work | Venue/year | Level | Core mechanism (minimal) | Baseline (from paper) | Baseline config (default/tuned) | Dataset / workload (perf eval) | Reported gain (setting) | Hardware / usable on A100? | Open source | Integration difficulty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **A. Placement / replication** |
| 1 | [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) (vLLM `--enable-eplb`, SGLang `--enable-eplb`) | repo 2025 | X, T(slow) | Replicates hot experts based on historical load, then bin-packs; two policies, hierarchical and global | No paper evaluation (algorithm repo). The LMSYS 96×H100 blog compares SGLang (TP16×6 + DP attention, EPLB off) against a simulated perfect EPLB | No paper evaluation; for the EPLB config in the LMSYS blog see #37 | No paper evaluation (see #37) | LMSYS: at large scale, prefill 1.49×, decode 2.54× (96×H100, DeepSeek-V3) | Pure Python algorithm, hardware-independent | MIT | **Already integrated**; need to confirm whether it can be combined with allgather_RS in 0.32 |
| 2 | Classic training-time work: [FasterMoE](https://github.com/thu-pacman/FasterMoE) (shadow experts) / [FlexMoE](https://arxiv.org/abs/2304.03946) / [SmartMoE](https://www.usenix.org/conference/atc23/presentation/zhai) / [Lazarus](https://arxiv.org/abs/2407.04656) | PPoPP'22 / SIGMOD'23 / ATC'23 / arXiv'24 | X, T | Dynamically replicate or migrate experts during training, or switch parallelism strategy online | Not checked paper by paper. Per the abstracts: FlexMoE compares against DeepSpeed, FasterMoE; SmartMoE against FasterMoE and others; all are training frameworks | FlexMoE: same model hyperparameters, untuned; SmartMoE: FasterMoE hand-tuned | Training data (not checked) | FlexMoE 1.70× over DeepSpeed on average; SmartMoE up to 1.88× over FasterMoE; Lazarus up to 5.7× under failures | Generic CUDA [inference: no Hopper dependency] | First three open source | Background only, not directly applicable to serving |
| 3 | [Lina](https://www.usenix.org/conference/atc23/presentation/li-jiamin) | ATC'23 | X | At inference time, dynamically allocates resources by expert popularity to balance all-to-all | vanilla DeepSpeed (DeepSpeed-MoE + PyTorch 1.10, NCCL 2.10 all-to-all, DeepSpeed version not given); Tutel used only for the training comparison; Ideal balanced gate as upper bound (§7.1) | Default (vanilla DeepSpeed), communication features same as the method | Enwik8, WMT En-De; lengths not given; real routing | p95 inference time reduced 1.63× on average (A100 testbed) | A100 | Not found | Medium |
| 4 | [ExFlow](https://arxiv.org/abs/2401.08383) | IPDPS'24 | X | ILP placement using inter-layer expert affinity; tokens stay on the GPU holding the expert, saving one Alltoall | DeepSpeed vanilla EP (2 Alltoalls per layer, version not given) (§V-C); the method's own inference framework not stated | Not stated | Pile (also C4, Dolma, Yelp); lengths not given; real routing | Throughput up to 2.2× (4×A100/node, HDR IB) | A100 | Says "will be available" | Medium-high (changes the positional semantics of attention) |
| 5 | [MoETuner](https://arxiv.org/abs/2502.06643) | arXiv'25 | X | Two-stage ILP: first cluster within a layer to balance token load, then assign to GPUs by cross-layer communication | Megatron-LM contiguous expert placement (all-to-all, version not given; the method modifies Megatron-LM on PyTorch 2.5.1) (§5.2) | Not stated (same parallel layout as the method) | WikiText-103, MiniPile, LAMBADA, enwik8; 100 inference steps; real routing | E2E 9.3% (single node) / 17.5% (multi-node), Mixtral, Megatron | H100/H200 (hardware-independent) | Not found | Medium (placement generated offline) |
| 6 | [CRAFT](https://arxiv.org/abs/2603.28768) | MLSys'26 | X | Sets replica counts per layer from the per-layer replication benefit and memory budget, avoiding EPLB over-replication | SGLang v0.4.8 + EPLB (BASE: placement only; EPLB: minimal replication); dispatch is an all-to-all the authors wrote with PyTorch + NCCL P2P, no DeepEP (§5.1) | Partially stated: EPLB minimal replication, default window; chunked prefill etc. shared | FinePDFs, Lambada, RedPajama arXiv; input 4096 / output fixed at 256; Poisson; real routing | 1.14× over EPLB on average (up to 1.2×); about 7× fewer replicas | **A100-80GB**, **SGLang 0.4.8** | Not found | Low-medium (just replace the EPLB policy) |
| 7 | [Sem-MoE](https://arxiv.org/abs/2503.04398) (formerly Speculative MoE) | ICLR'26 | X | Clusters experts offline by co-activation; online, routes requests to the DP rank holding their hot experts | SGLang (version not given), MoETuner embedded in SGLang; the method is an SGLang plugin, DeepEP all-to-all (§4.3) | Not stated; MoETuner ported by the authors | MMLU, lmsys-chat-1m, ShareGPT (prompts); fixed lengths (values not given); 10–175 req/s; real routing | Reduces a2a communication volume (see the paper for numbers) | Implemented in SGLang | Not found | Medium |
| 8 | [UltraEP](https://arxiv.org/abs/2606.04101) | arXiv'26 | X, T(per micro-batch) | Replicates per micro-batch and per layer based on actual post-gating load; moves expert weights with a persistent tile-streaming kernel | Megatron-LM (commit e93814b), SGLang v0.5.9+bbe9c7e, EPLB, LPLB, EPLB++, Ideal; both sides use DeepEP hybrid-ep v1.2.1 (§8.1); prefill only | Integration tuned: EPLB integration and DeepEP optimized by the authors | Codeforces, SWE-bench, DAPO-Math, GPQA, LongBench, etc.; prefill only; Poisson; replays SGLang routing traces | Reaches 94.3% of the force-balanced ideal; 1.49× over imbalanced; prefill 1.56× over SGLang | rack-scale (64 GPU/rack), **prefill only** | Not found | High (depends on rack-level scale-up bandwidth) |
| 9 | [MegaFlux](https://arxiv.org/abs/2610.00671) | arXiv'26 | X, G | Runtime hot-expert replication inside an MoE megakernel, pipelining replica weight transfer with compute | The same TRT-LLM CuTeDSL MegaMoE kernel (fixed placement); Megatron-Core, UltraEP (DeepEP 2.1.0 + TE 2.9.0 grouped GEMM); Mixture-of-Kittens 0.1.0; end-to-end on vLLM 0.27.1 (§4.1, §4.4) | Settings aligned but not tuned: same precision, same replica budget | kernel: Qwen3-30B-A3B real routing on PG19/InfiniteBench + Zipf (κ≈3/6) + balanced; end-to-end 160 LongBench-Pro requests, prefill only | Forward geometric mean 1.45×, vLLM end-to-end 1.13–1.26× | 8×B200 | Not checked | — |
| 10 | [Libra](https://github.com/SNU-ARC/Libra) | ICLR'26 | X | Lookahead gating predicts hot experts; replicates by locality and splits tokens, overlapped with local MoE compute | SGLang v0.4.10, EPLB, Lina (reimplemented); AllGather dispatch (README) | Partially stated (repo only): EPLB static, 1 redundant expert per GPU | 8 datasets (incl. gsm8k, lmsys-chat-1m); input 1024; prefill only; 2/4 requests per GPU; real routing | prefill throughput up to +19.2% | 8×H200; prefill only | Yes | — |
| 11 | [PROBE](https://arxiv.org/html/2602.00509v2) | arXiv'26 | X | Predicts next-layer routing; a solver plans replication and token assignment; staged prefetch | SGLang static EP, DeepSeek EPLB (2 redundant slots); DeepEP normal all-to-all (§6.1); versions not given | Partially stated: EPLB 2 redundant slots per rank; batch and chunk shared | Alpaca-zh, CodeAlpaca, HumanEval, repeated-prompt set; decode 512–1536 per rank; real routing | Imbalance ratio 2.13 → 1.09; prefill 1.32×, decode 1.26× | 8×Hopper-141GB | Not checked | — |
| 12 | [GRACE-MoE](https://arxiv.org/html/2509.25041v4) | arXiv'26 | X | Expert grouping + dynamic replication of hot experts + locality-aware replica routing | Tutel, MegaBlocks, vLLM, C2R, Occult; the method builds on MegaBlocks (PyTorch 2.5, Triton 3.1) (§6.1) | Not stated | WikiText-2; batch 256, prefill 128, decode 16; offline; real routing | End-to-end up to 4.66× | A100-SXM4-80GB, 2 nodes (25 Gbps Ethernet); includes Qwen3-30B-A3B | Not open source | — |
| 13 | [Director](https://arxiv.org/abs/2607.08782) | INFOCOM'26 | X | Predicts routing; proactively places and migrates experts online | DeepSpeed-MoE default placement, offline (MoETuner-style), online reactive (SmartMoE/FasterMoE/FlexMoE-style), all reimplemented; the method builds on Colossal-AI | Default placement; others not stated (reimplemented) | Mix of MATH500, WikiText-103, LiveCodeBench; lengths not given; real routing | Latency reduced 11–55% | RTX 4090, H200; includes Qwen3-30B-A3B | Not checked | — |
| **B. Token-level dynamic scheduling / reassignment** |
| 14 | [HarMoEny](https://arxiv.org/abs/2506.12417) | arXiv'25 | X, T | Each batch, reassigns tokens to idle GPUs; idle GPUs asynchronously prefetch the corresponding experts from host memory | DeepSpeed-MoE (Tutel), FastMoE, FasterMoE, ExFlow (versions not given); the method is custom PyTorch (§5.1) | Partially set: DeepSpeed capacity factor raised to avoid token dropping; rest not stated | bookcorpus, wikitext, wmt19 + synthetic; lengths not given; real routing + synthetic hotspot α | Under heavy skew, throughput +37–70%, TTFT −34–41% | 8×V100 (DGX-1) | [GitHub](https://github.com/sacs-epfl/HarMoEny) | Medium-high |
| 15 | [Capacity-Aware Inference](https://arxiv.org/abs/2503.05066) | ICLR'26 | X/G | Sets a capacity per expert; excess tokens are dropped or rerouted to local experts (Expanded Drop) | The same model without a capacity limit (dropless), and Expert Drop; Megatron-LM DP8+EP8, all-to-all (§5.1) | Same setup (method off) | Data not given; batch 8K × 512 forward; real routing; accuracy incl. GSM8K 5-shot | Mixtral 1.85×; Qwen3-MoE 1.31× (accuracy 75.6→74.8); 8×H20 | Hardware-independent | [GitHub](https://github.com/CASE-Lab-UMD/Capacity-Aware-MoE) | **Low** (only routing changes, but lossy) |
| 16 | [LLEP](https://arxiv.org/abs/2601.17111) | ICML'26 | X | When max/mean exceeds λ (1.3), sends overflow tokens together with expert weights (P2P) to the least-loaded GPU | Standard EP implemented by the authors (Alg. 1, torch NCCL all-to-all + P2P), not an external system (§4) | Same implementation, untuned (custom naive EP) | Layer: 16K/32K tokens per GPU, synthetic (30–95% of tokens into 1/4/16 experts); end-to-end Megatron-Math forward | gpt-oss-120b E2E 1.9×, single layer up to 5–6× (8×H200, pure PyTorch) | Hardware-independent (NCCL a2a + P2P) | [GitHub](https://github.com/SalesforceAIResearch/LeastLoadedEP) | Medium |
| 17 | [DeepSeek LPLB](https://github.com/deepseek-ai/LPLB) (+ [SGLang integration](https://www.lmsys.org/blog/2026-06-26-waterfill-lplb)) | repo 2025 / blog 2026 | X, T(per batch) | On top of EPLB redundant replicas, solves an LP per batch to split where tokens go | LPLB README has no experiments; LMSYS Waterfill blog: the same SGLang build (commit a462e0f) with EPLB off / static EPLB (red0/16/32), DeepEP normal mode | README has no evaluation; the blog is an A/B under the same setup | MMLU, GPQA, GSM8K prompts; max_tokens=1; batch 1000, concurrency 256, rate=inf; real routing | Up to +7.34% in SGLang; about −1% without replicas (2×8 Hopper, DeepEP) | Depends on DeepEP/NVSHMEM (Hopper only in practice) | MIT; SGLang PR #24515 | Not directly usable on A100 |
| 18 | [EasyBalance](https://arxiv.org/abs/2608.07964) | ICML'26 | X, T(cross-layer) | Multiple micro-batches sit at different layers; each step greedily picks a set of cross-layer workloads to execute together, so loads from different layers offset each other | vanilla (no cross-layer merging); EPLB as an orthogonal, stackable technique (§5.2, §5.3); the method is a custom prototype (EasyInfra repo, torch all_to_all_single) | Same setup (method off); only the method's own hyperparameters tuned | LongBench; 16×4K tokens per GPU; offline; real routing | GPU under-utilization reduced 40%+; Qwen3-30B from 0.37 to 0.21 (EP8) | **8×A800**, **Qwen3-30B-A3B** | [GitHub](https://github.com/yize-wu/EasyInfra) | Medium-high (requires scheduler and micro-batch changes) |
| 19 | [AMoE (Asynchronous EP)](https://arxiv.org/html/2505.08944v2) | arXiv'25 | X | Removes inter-layer synchronization; per-layer token queues re-form batches on demand; attention and experts disaggregated | Modified SGLang (decode only); the method is a custom system built on vLLM model execution (§5) | Modified (weakened): prefill removed, GQA replaced by MQA; config not stated | No prefill; uniformly random lengths (output 70–500); Poisson; synthetic (exponential distribution fitted to Dolly) | Throughput up to 2.7× | 8×A100-80GB, 16×A100-40GB; modified Mixtral | Not checked | — |
| **C. Kernel level: irregular per-expert token counts** |
| 20 | [MegaBlocks](https://arxiv.org/abs/2211.15841) | MLSys'23 | G | Expresses MoE as block-sparse matmul, dropless | End-to-end: Tutel MoE in Megatron-LM (capacity factor 1/1.5/2 and dynamic capacity) and dense Megatron; kernel: cuBLAS batched matmul (§6); training | Partially tuned: swept Tutel capacity factor and took the best; each system uses its largest micro-batch; cuBLAS untuned | kernel: uniform routing; training: The Pile, seq 1024 | Training up to 40% faster than Tutel | A100 | [GitHub](https://github.com/databricks/megablocks) (archived) | Background |
| 21 | [ScatterMoE](https://arxiv.org/abs/2403.08245) | arXiv'24 | G | Triton `scatter2scatter`: pads only indices, not embeddings; fuses gather/scatter with grouped GEMM | HuggingFace naive implementation, MegaBlocks (sparse and memory-efficient variants), PyTorch implementation (versions not given) (§4); mostly single GPU | Not stated (MegaBlocks used a smaller batch) | kernel: T=61,440; training batch 256×2048, data not given; routing not given | Training throughput +38% over MegaBlocks, inference memory about 54% | **A100**, Triton | [GitHub](https://github.com/shawntan/scattermoe) | Low-medium (similar approach to vLLM fused_moe) |
| 22 | [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | repo 2025–26 | G | Three grouped GEMM layouts: contiguous (aligned to block M) / masked (decode + CUDA graph) / k-grouped; Mega MoE added in 2026.04 | Library, no paper evaluation | Library, N/A | Library, N/A | — | **SM90/SM100 only** | MIT | Not usable on A100; layout design can be borrowed |
| 23 | [Static Batching of Irregular Workloads](https://arxiv.org/abs/2501.16103) | arXiv'25 | G | Single kernel: a `TilePrefix` prefix sum maps blocks to (expert, tile) at runtime; each expert can use a different tiling; busy and non-busy experts interleaved | No comparison, only reports percentage of hardware peak (§5) | No baseline | 4096 tokens, 64 experts, top-8; handcrafted balanced/best/worst cases | H800 up to 91% of peak (**worst case 59%**), H20 95% | H800/H20, uses WGMMA | Not found | Medium (idea portable to SM80) |
| 24 | [MoEShard](https://arxiv.org/abs/2503.08467) | EuroMLSys'25 | X→G | TP-shards each expert (W_in by column, W_out by row); every GPU holds shards of all experts; computes in one pass with MegaBlocks block-sparse | DeepSpeed-MoE with EP enabled (version not given) (§4.1); encoder inference | Partially set: EP on, capacity factor=min(|E|,50) | BookCorpus (encoder); batch 10–450 × 120; synthetic hotspot routing | TTFT up to 6.4× over DeepSpeed (4×A100-80GB, Switch-Base encoder) | **A100** | [GitHub](https://github.com/sacs-epfl/moe-inference) | Medium (equivalent to MoE TP, see Gap G1) |
| 25 | [Triton persistent cache-aware grouped GEMM](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/) | PyTorch blog 2025-08 | G | Persistent grid (=#SM) + grouped tile ordering for better L2 hit rate + TMA descriptors built on device | PyTorch for-loop grouped GEMM (end-to-end), unoptimized Triton grouped GEMM (micro); training (torchtitan) | Not stated (own ablation + naive loop) | GEMM shapes of 4 groups × 8192 or 8 groups × 4096; training data not given | Up to 1.50× over baseline Triton (H100) | TMA part Hopper only; persistent grid and ordering portable | torchtitan; vLLM PR #19443 | Medium |
| 26 | [MonoMoE](https://arxiv.org/abs/2609.04244) | arXiv'26 | G | Weight-major persistent megakernel: tokens on the MMA N dimension, CTAs partitioned by expert-weight tile, avoiding per-expert token padding | vLLM Triton fused_moe (called vLLM Grouped GEMM in the paper), FlashMoE-FP8; the method is integrated into vLLM, end-to-end uses TP (Qwen single GPU, GLM/DeepSeek TP8), not EP (§4.1); versions not given | Tuned: vLLM per-shape tuned fused_moe configs, both on CUDA graph | kernel: decode 1–8 tokens, synthetic routing; end-to-end vLLM Sonnet: 50 requests, 1600 in / 200 out; accuracy GSM8K 5-shot, HumanEval | Whole routed-MoE operator up to 1.54× over vLLM Triton grouped GEMM; TPOT −18.7% (H200, FP8) | H200 | Paper says it is in FlashInfer | Medium (idea portable) |
| 27 | [ExpertPlex](https://arxiv.org/abs/2607.18002) | arXiv'26 | G | One adaptive persistent kernel per MoE GPU, scheduling grouped GEMM by tile; prefill/decode share expert weights | All based on SGLang: colocated deployment, ChunkedPrefill, PD disaggregation, PDMux; communication micro-benchmark against DeepEP v1 (§7.1) | Partially tuned: only chunk size tuned; the method's layout is searched | Lengths sampled from ShareGPT, LooGLE; Poisson; real routing | goodput up to 2.01× (vs PD disaggregation) | H800 | Not checked | — |
| 28 | [TritonMoE](https://arxiv.org/html/2605.23911) | arXiv'26 | G | Triton fusion of route, permute, grouped GEMM (gate+up fused), combine | MegaBlocks dMoE, PyTorch cuBLAS per-expert loop; no comparison against vLLM fused_moe (§4.7, §6) | Not stated, appears default; MegaBlocks grouped-GEMM extension not enabled | 32–2048 tokens; uniform + Zipf α=1.2/2.0; no end-to-end | 1.18–1.31× on Mixtral (vs MegaBlocks); 0.70× on Qwen2-MoE at α=2.0 | Single A100-80GB (MI300X only for correctness) | Not checked | — |
| 29 | [SonicMoE](https://arxiv.org/abs/2512.14080) | arXiv'25 | G | Grouped GEMM overlapping IO with compute; rounds each expert's token count to a multiple of the tile (changes routing) | ScatterMoE BF16 kernel, tuned DeepGEMM, plain top-K | Third-party not stated; DeepGEMM strengthened by the authors (DeepGEMM++) | T=16K–131K; training FineWeb-Edu, ctx 4096; standard top-K routing | token rounding gives 1.16× kernel speedup on Hopper | H100, Blackwell; training | Not checked | — |
| 30 | [EPS-MoE](https://arxiv.org/abs/2410.12247) | arXiv'24 | G, X | Chooses between GroupGemm and DenseGemm based on load, and pipelines compute with communication | vLLM (TP+TP, kernels tuned), DeepSeek-V2 published throughput; the method is integrated into vLLM (§5); §4.2 explicitly does not handle load balancing | Claims tuning (kernels tuned to best), no details | prefill only, seq 1K–16K; data not given; routing not given | prefill throughput up to +52.4% | H800 (A100 only for all2all profiling) | Not checked | — |
| 31 | [PyTorch locality-aware MoE kernel blog](https://pytorch.org/blog/accelerating-moe-model/) | blog 2024-11 | G | SplitK and column-major tile ordering for vLLM Triton fused_moe | vLLM Triton fused_moe kernel | Not stated | Mixtral decode, M=2–512; routing not given | Kernel up to 4× on A100; end-to-end 70% (preliminary) | A100, H100; Mixtral decode; FP16 | — | — |
| **D. EP communication–computation fusion / overlap** |
| 32 | [Comet](https://arxiv.org/abs/2502.19811) (code in [Flux](https://github.com/bytedance/flux)) | MLSys'25 | X(indirect) | Fine-grained overlap based on data dependencies; thread blocks split into communication and compute types, allocated adaptively from profiling | Megatron-Cutlass, Megatron-TE, FasterMoE, Tutel (all on Megatron-LM git 6dbe4c) (§5.1) | Same parallel layout; rest not stated; only Comet itself is profiled per config | No dataset; 8192/16384 tokens; synthetic (std of per-expert token counts 0–0.05) | Single layer 1.96×, E2E 1.71× (8×H800; 1.19–1.46× on L20 PCIe) | Paper says portable to Ampere; **Flux builds for SM80** (AG+grouped GEMM, grouped GEMM+RS) | Flux Apache-2.0 | Medium-high |
| 33 | [FlashMoE](https://arxiv.org/abs/2506.04667) (formerly FlashDMoE) | NeurIPS'25 | X, G | dispatch + expert GEMM + combine in one persistent kernel; NVSHMEM one-sided writes; a scheduler warp dispatches tasks in tile-readiness order | Comet, FasterMoE, Megatron-CUTLASS, Megatron-TE (Megatron v0.11.0); single-layer forward only; FlashDMoE in FP32, baselines in FP16 | capacity factor 1.0; baselines FP16, method FP32 (not equivalent) | Synthetic single layer, ≤16K tokens per GPU; no imbalance experiments | Paper: on 8×H100, latency up to 6.4× lower, throughput 5.7× (**FlashMoE in FP32, baselines in FP16**); README: Qwen-30B single layer up to 5.1× on A100 | **SM70+**; README states multi-node tested **with libfabric on Slingshot-11** | [GitHub](https://github.com/osayamenja/FlashMoE) | High (research prototype, experiments used a capacity factor) |
| 34 | [Triton-distributed](https://arxiv.org/abs/2504.19442) / [TileLink](https://arxiv.org/abs/2503.20313) | arXiv'25 / MLSys'25 | X | Adds OpenSHMEM-style communication primitives to Triton for tile-level overlap kernels (AG+GEMM, GEMM+RS, EP a2a) | TileLink: cuBLAS+NCCL, CUTLASS+NCCL, vLLM fused GroupGEMM (single layer), end-to-end vs PyTorch (§7.2); Triton-distributed: PyTorch+NCCL (TP-MoE), DeepEP (EP all-to-all) | TileLink: same parallel config; Triton-distributed: not stated, some baselines acknowledged as weak | Fixed shapes (S=8192 etc.), TP-MoE; routing not given | TileLink 1.17–20.76× (8×H800); EP a2a 137µs vs DeepEP 182µs (32×H800) | Roadmap lists SM80; tested mainly on H800/H20 | [GitHub](https://github.com/ByteDance-Seed/Triton-distributed) | Medium-high (same Triton stack as vLLM) |
| 35 | [DeepEP](https://github.com/deepseek-ai/DeepEP) / [pplx-kernels](https://github.com/perplexityai/pplx-kernels) | repo 2025–26 | X | dispatch/combine implemented with NVSHMEM/IBGDA (DeepEP V2 switched to NCCL Gin) | Library, no paper evaluation | Library, N/A | Library, N/A | pplx EP8 NVLink dispatch about 42µs (1 token/GPU) | **Hopper+ / sm_90a**; pplx deprecated, moved to pplx-garden | Yes | Not usable on A100 |
| 36 | [MegaScale-Infer](https://arxiv.org/abs/2504.02263) | SIGCOMM'25 | X | Disaggregated attention and FFN deployment, ping-pong micro-batch pipeline; custom M2N communication library; replicates hot experts by popularity | vLLM, TensorRT-LLM (versions not given; baselines mainly use TP, TRT-LLM uses EP for the expert part) (§7.1) | Not stated; the method's deployment plan is searched | Production data, median input 571 / output 159; decode; real routing | Per-GPU decode throughput up to 1.9×; M2N 4.2× faster than NCCL | Ampere (A800 class) + H20/L40S | Not found | High (architecture-level change) |
| **E. Measurements of imbalance in vLLM/SGLang deployments** |
| 37 | [LMSYS: Large-scale EP on 96 H100](https://lmsys.org/blog/2025-05-05-large-scale-ep/) | blog 2025-05 | X | Defines balancedness, measures EPLB gains | SGLang TP16×6 (DP attention), DeepSeek's published profile, simulated perfect EPLB | TP16 baseline not stated; EPLB uses same-distribution data, 32 redundant experts | Prompts not named; prefill 1K/2K/4K, decode input 2K; real routing | Balancedness "strongly correlated" with throughput; imbalance gets worse with larger EP; EPLB prefill 1.49×, decode 2.54× | H100 | SGLang | — |
| 38 | [ZeRO-Prefill](https://arxiv.org/abs/2605.02960) (includes skew measurements) | arXiv'26 | X | Replaces per-layer activation a2a with asynchronous weight AllGather, sidestepping stragglers | vLLM v0.11.0 native DP+EP, DP+TP, TP+EP, TP+TP, PP+PP, plus the PrefillOnly scheduler ported to vLLM v0.11.0 (§8.1); prefill only | Swept parallel strategies and took the best; rest vLLM defaults (incl. default chunked prefill) | 6 datasets, 73.8K requests + random prompts; input 50–128K, output fixed at 1; offline; real routing | **Qwen3-30B-A3B on A100+vLLM: expert max/min token ratio 16.15×** (aggregated over 48 layers); the system itself 1.34–1.37× (Qwen3-235B) | A100/H100/H200 | Not found | — |

---

## 2. Per-paper notes

### A. Placement / replication

**1. DeepSeek EPLB**: [repo](https://github.com/deepseek-ai/EPLB); [vLLM EP docs](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html); [SGLang EP docs](https://docs.sglang.io/advanced_features/expert_parallelism.html)
- **Baseline (checked against the paper)**: No paper evaluation (algorithm repo). The LMSYS 96×H100 blog compares SGLang (TP16×6 + DP attention, EPLB off) against a simulated perfect EPLB
- **Baseline config (default/tuned)**: The repo itself has no evaluation. For the EPLB comparison config in the LMSYS 96×H100 blog, see #37.
- **Dataset / workload**: The repo has no evaluation; for the workload of the LMSYS EPLB evaluation, see #37.
- Level: X; T on a slow time scale.
- Mechanism: Based on the historical per-expert load within a window, first replicate hot experts, then bin-pack replicas onto GPUs. The hierarchical policy tries to keep experts of the same group on the same node; the global policy targets decode and large EP.
- vLLM: `--enable-eplb`, with parameters `window_size` (default 1000 steps), `step_interval` (default 3000), `num_redundant_experts`, `log_balancedness`. The vLLM docs define balancedness as mean/max tokens per expert. vLLM's default all2all backend is `allgather_reducescatter`; the DeepEP-related backends require DeepEP/DeepGEMM.
- SGLang: `--moe-a2a-backend none` is the default and uses All-Reduce/All-Gather for dispatch. `pplx` requires sm_90a.
- Limitations: Reflects only historical statistics and cannot capture random fluctuation within a batch (which is exactly what LPLB addresses); replicas consume memory (see CRAFT).
- Integration: Already available. **To confirm**: whether EPLB works on A100 + allgather_RS in 0.32, and the cost of replicas squeezing KV cache on A100-40GB.

**2. Classic training-time work (background only)**
- **Baseline (checked against the paper)**: Not checked paper by paper. Per the abstracts: FlexMoE compares against DeepSpeed, FasterMoE; SmartMoE against FasterMoE and others; all are training frameworks
- **Baseline config (default/tuned)**: FlexMoE: DeepSpeed (1 expert per GPU), FasterMoE, all hyperparameters fixed per model (top-2, capacity factor 1.0, aux loss 0.001) (§5.1); FasterMoE's shadowing setting not stated. SmartMoE: For fairness of comparison, we manually tune hyper-parameters of FasterMoE (§7.1); DeepSpeed uses only system-side optimizations; Alpa is simulated using the parallelization recommended in its paper, not actually run.
- **Dataset / workload**: Training-time work; datasets not checked paper by paper.
- [FasterMoE](https://github.com/thu-pacman/FasterMoE) (PPoPP'22): dynamic shadowing, broadcasts hot expert parameters to all workers; a performance predictor decides which experts to shadow. Merged into FastMoE.
- [FlexMoE](https://arxiv.org/abs/2304.03946) (SIGMOD'23): heuristically adjusts expert replication and placement dynamically during training. 1.70× over DeepSpeed on average, 1.30× over FasterMoE on average.
- [SmartMoE](https://www.usenix.org/conference/atc23/presentation/zhai) (ATC'23, [code](https://github.com/zms1999/SmartMoE)): builds a pool of parallelization strategies offline and selects from it online. Up to 1.88× over FasterMoE, up to 64 GPUs.
- [Lazarus](https://arxiv.org/abs/2407.04656) (arXiv 2024, v2 2025; venue not found): allocates replicas by popularity while also accounting for fault recovery. Up to 5.7× under frequent failures.
- Common ground: all adjust at iteration granularity, amortizing weight migration cost over training steps. A serving decode step is only on the order of ms, so this assumption may not hold **[inference]**.

**3. Lina**: [ATC'23](https://www.usenix.org/conference/atc23/presentation/li-jiamin), [arXiv](https://arxiv.org/abs/2210.17223)
- **Baseline (checked against the paper)**: vanilla DeepSpeed (DeepSpeed-MoE + PyTorch 1.10, NCCL 2.10 all-to-all, DeepSpeed version not given); Tutel used only for the training comparison; Ideal balanced gate as upper bound (§7.1)
- **Baseline config (default/tuned)**: We use the vanilla DeepSpeed as the Baseline; both sides enable hierarchical all-to-all and disable Random Token Dropping (§7.1). DeepSpeed version, capacity factor, batch not given. The method's own partition size of 30 MB and path length of 3 were chosen by sensitivity sweeps (§7.2.2, §7.3.2).
- **Dataset / workload**: Enwik8 test set (Transformer-XL), WMT En-De (BERT-Large); generalization tests use IMDB, Twitter, WMT Fr/Ru (§7.1). Lengths and request pattern not given; about 1000 batches run over the test sets. Real routing; Ideal is a gate modified to be balanced. No accuracy evaluation.
- Level: X. The inference part dynamically allocates resources by expert popularity so that all-to-all transfer volume and bandwidth usage are balanced across devices.
- Gain: p95 inference time reduced 1.63× on average. A100 testbed (search snippets indicate up to 16 A100, 100Gbps IB). Built on DeepSpeed-MoE.
- Integration: Medium. Similar idea to EPLB; no open-source code found.

**4. ExFlow**: [arXiv 2401.08383](https://arxiv.org/abs/2401.08383) (IPDPS'24)
- **Baseline (checked against the paper)**: DeepSpeed vanilla EP (2 Alltoalls per layer, version not given) (§V-C); the method's own inference framework not stated
- **Baseline config (default/tuned)**: No statement on baseline tuning; batch and version not given (§V-C); top-1 gating, variable token capacity. The method's profiling sample counts of 1000/3000 were chosen by sweeps (§V-G).
- **Dataset / workload**: Pile eval set; affinity transfer tests use C4, Dolma, Yelp (§V-A). Lengths and request pattern not given. Routing comes from a GPT-MoE the authors trained on Pile. No accuracy evaluation.
- Level: X (mainly saves communication and does not address token load imbalance; the paper's ILP only constrains each GPU to hold the same number of experts).
- Mechanism: First AllGather all request contexts so any GPU can compute attention locally; tokens therefore need not be sent back to their original GPU after the expert computation, saving one Alltoall per layer. Then place experts by inter-layer affinity so tokens stay local as much as possible.
- Gain: Throughput up to 2.2×, cross-GPU routing latency reduced by up to 67%. Hardware is Wilkes3: **4×A100-80GB per node with NVLink**, dual-rail HDR200 IB. The topology is very similar to Perlmutter.
- Open source: the paper says "will be available" ([YJHMITWEB/ExFlow](https://github.com/YJHMITWEB/ExFlow)); not confirmed to be public.

**5. MoETuner**: [arXiv 2502.06643](https://arxiv.org/abs/2502.06643)
- **Baseline (checked against the paper)**: Megatron-LM contiguous expert placement (all-to-all, version not given; the method modifies Megatron-LM on PyTorch 2.5.1) (§5.2)
- **Baseline config (default/tuned)**: batch and capacity factor not stated; baseline and method use the same layout (EP4-TP2 on 8×H100, EP4-TP4 on 16×H200, §5.1), differing only in placement. The method uses a Gurobi tolerance of 0.025 with no justification.
- **Dataset / workload**: WikiText-103, MiniPile, LAMBADA, enwik8 (Mixtral-8x7B, Megatron-LM); 100 inference steps measured after 100 warmup steps, batch not given (§5.1–5.2). Real routing (profiled on a small subset).
- Level: X. The first ILP clusters experts within a layer to balance token load; the second ILP assigns clusters to GPUs by the communication cost between adjacent layers. The basis is that a token's routing in adjacent layers is correlated.
- Gain: Mixtral-8x7B on Megatron-LM, E2E 9.3% (8×H100) / 17.5% (16×H200); tail token latency reduced 36% / 27%.
- Integration: Medium. Computes expert_map offline and could serve as an alternative EPLB policy. Not open source.

**6. CRAFT**: [arXiv 2603.28768](https://arxiv.org/abs/2603.28768) (MLSys'26)
- **Baseline (checked against the paper)**: SGLang v0.4.8 + EPLB (BASE: placement only; EPLB: minimal replication); dispatch is an all-to-all the authors wrote with PyTorch + NCCL P2P, no DeepEP (§5.1)
- **Baseline config (default/tuned)**: EPLB = minimal replication with 1 replica per GPU per layer, default 10-minute window; all systems share chunked prefill 4096, DP + TP-attention + EP, NCCL P2P all-to-all, BF16. No statement on tuning or fairness (§5.1). CRAFT's own R=8 was chosen by a sweep (Appendix B), with a window of 1200 iterations (2× the EPLB default). Note that EPLB uses 7.25–7.5× more replicas than CRAFT.
- **Dataset / workload**: FinePDFs (German, Japanese), Lambada, RedPajama arXiv, and mixtures SYN1–4; chunked to 4096 tokens with a fixed-size output length of 256 tokens; Poisson arrivals, goodput taken at the knee (§3.1, §5.1). Real routing (3000 batches per workload). Whether ignore_eos is set is not stated.
- Level: X.
- Key observations (reported by the paper): EPLB over-replicates; beyond about 16 replicas, balancedness barely improves; in some layers the hottest expert's load exceeds the mean by 27×; EPLB replicas shrink KV cache by 19–75%, and on 6-node Kimi-K2 goodput is actually **lower than without replication**; imbalance gets worse as the cluster grows.
- Mechanism: Within a memory budget, sets each layer's replica count from that layer's replication benefit.
- Gain: 1.14× over EPLB on average (up to 1.2×), about 7× fewer replicas. **Hardware p4de (8×A100-80GB/node, EFA), framework SGLang v0.4.8**, models DeepSeek-R1 / Kimi-K2.
- For this project: A100-40GB has tighter memory, so "replicas competing with KV cache for memory" will be more pronounced **[inference]**.

**7. Sem-MoE (Speculative MoE → Semantic Parallelism)**: [arXiv 2503.04398](https://arxiv.org/abs/2503.04398) (ICLR'26)
- **Baseline (checked against the paper)**: SGLang (version not given), MoETuner embedded in SGLang; the method is an SGLang plugin, DeepEP all-to-all (§4.3)
- **Baseline config (default/tuned)**: SGLang version, TP/DP, batch, CUDA graph, chunked prefill all not given; MoETuner was ported into SGLang by the authors (§4.3). The method's θ and other parameters not given. GPU model not given; the 2.78× comes from the baseline's queue saturating; Fig. 5a includes a simulated baseline.
- **Dataset / workload**: MMLU, lmsys-chat-1m, ShareGPT-Vicuna-unfiltered (prompts only); we set the input length and output length fixed, but no values given; Attn-TP inputs 256/512/1024; Attn-DP 10–175 req/s, Attn-TP 1 req/s (§4.2–4.4). Real routing, 20% of data for profiling and 80% for requests. No accuracy evaluation.
- Level: X. Clusters and places experts offline by co-activation; in the Attention-DP configuration, routes each request to the rank holding the experts it is likely to activate (inter-request); in the Attention-TP configuration, reshuffles tokens (intra-request).
- Integrated into SGLang (per the paper); no public repo found.
- Note: its goal is to reduce a2a communication volume. With an allgather/RS-style dispatch, tokens are already broadcast to all ranks, so it is questionable whether this gain still exists **[inference]**.

**8. UltraEP**: [arXiv 2606.04101](https://arxiv.org/abs/2606.04101)
- **Baseline (checked against the paper)**: Megatron-LM (commit e93814b), SGLang v0.5.9+bbe9c7e, EPLB, LPLB, EPLB++, Ideal; both sides use DeepEP hybrid-ep v1.2.1 (§8.1); prefill only
- **Baseline config (default/tuned)**: We optimize its integration into SGLang and Megatron-LM on RSNs for negligible balancing overhead (§8.1); We tune DeepEP for expert transfer (§8.5); EPLB rebalances every 50 prefill steps. Number of EPLB redundant slots not given. Method parameters (u_min=1024, β=1.01, etc.) not justified. Only prefill TTFT measured.
- **Dataset / workload**: Codeforces, SWE-bench, DAPO-Math-17K, GPQA, OpenScience, and a Mixed set that adds LongBench; lengths from hundreds to tens of thousands of tokens, only prefill TTFT measured; Poisson arrivals (§8.1–8.2). Routing: full routing traces recorded from SGLang under full load and replayed; the simulation in Fig. 15 uses a power law with parameters not given.
- Level: X, rebalanced per micro-batch and per layer (T).
- Mechanism: A quota-driven planner produces a plan from the actual post-gating load (the solver uses only 1 SM, 0.111 ms); a persistent tile-streaming kernel pushes expert weights tile by tile to the GPUs holding the replicas; relay fan-out spreads hotspot traffic.
- Gain: Reaches 94.3% of the force-balanced ideal throughput; inter-rank imbalance drops from 1.30–4.01 to 1.01–1.04; serving prefill 1.56× over SGLang.
- Limitations: Depends on rack-scale scale-up bandwidth (64 GPU/rack). The paper states explicitly that moving weights across nodes on 4/8-GPU nodes is "prohibitively expensive", and argues that decode is memory-bound, so prefill is the main target of balancing. Not open source.

**9. MegaFlux**: [arXiv 2610.00671](https://arxiv.org/abs/2610.00671)
- Level: X, G. Runtime hot-expert replication inside an MoE megakernel; tokens are grouped into tile-aligned blocks, and replica weight transfer is pipelined with compute.
- **Baseline (checked against the paper)**: The same TRT-LLM CuTeDSL MegaMoE kernel (fixed placement); Megatron-Core, UltraEP (DeepEP 2.1.0 + TE 2.9.0 grouped GEMM); Mixture-of-Kittens 0.1.0; end-to-end on vLLM 0.27.1 (§4.1, §4.4).
- **Baseline config (default/tuned)**: For a fair comparison, we implement a BF16 variant of MegaFlux and evaluate three other baselines in BF16; MegaFlux and UltraEP use the same replica budget (§4.4); MoK unmodified. However, the main results compare MXFP4/FP8 against no replication, with no comparison against EPLB. Method parameters fixed at 25% headroom, β=128, λ=12.
- **Dataset / workload**: kernel: Qwen3-30B-A3B real routing on PG19 and InfiniteBench retrieval, OLMoE training data, 1K–64K tokens per rank, binned by κ, plus Zipf (α tuned to κ≈3 or 6) and balanced (κ=1); end-to-end 160 LongBench-Pro prompts (DeepSeek-V4-Pro, vLLM), measured only until each request emits its first token (§2.2, §4.1, §4.6). Only numerical correctness checks.
- Hardware/models: 8×B200; DeepSeek-V4-Pro end-to-end, synthetic 7168/2048 top-8 shapes. Imbalance measured with the κ metric and Zipf (κ≈3/6) as well as real traces (incl. Qwen3-30B-A3B).
- Gain: Forward geometric mean 1.45×, vLLM end-to-end 1.13–1.26×. Blackwell only.

**10. Libra**: [GitHub](https://github.com/SNU-ARC/Libra), [ICLR'26 poster](https://iclr.cc/virtual/2026/poster/10009029) (ICLR'26)
- Level: X. Lookahead gating predicts hot experts; replicates by locality and splits tokens, overlapped with local MoE compute.
- **Baseline (checked against the paper)**: SGLang v0.4.10, EPLB, Lina (reimplemented); dispatch is AllGather (README).
- **Baseline config (default/tuned)**: Only visible from the repo (README, REPRODUCE.md): TP=DP=EP=8 + DP attention, 8×H200; EPLB statically places 8 redundant hot experts (1 per GPU), with statistics from the first 1.6M tokens of the same dataset; Lina reimplemented by the authors. The paper PDF was blocked by OpenReview and not read. Libra allows up to N extra experts per GPU while EPLB has 1 per GPU per layer, so the budgets may not be equal.
- **Dataset / workload**: (repo README / REPRODUCE.md) bookcorpus, codeforces, deepseek_prover, fineweb, gsm8k, hellaswag, humanevalplus, lmsys_chat_1m; concatenated text with INPUT_LEN=1024, prefill only; 2 or 4 requests per GPU, 25 or 12 iterations per dataset. Real routing (token→expert table recorded and replayed). Paper PDF not read.
- Hardware/models: 8×H200; Qwen3-235B-A22B, GLM-4.5; prefill only. prefill throughput up to +19.2%. The OpenReview PDF could not be opened; details come from the README.

**11. PROBE**: [arXiv 2602.00509](https://arxiv.org/html/2602.00509v2)
- Level: X. Predicts next-layer routing; a solver plans replication and token assignment; staged prefetch.
- **Baseline (checked against the paper)**: SGLang static EP (called the standard EP baseline in the paper), DeepSeek EPLB (2 redundant slots); DeepEP normal all-to-all (§6.1); versions not given.
- **Baseline config (default/tuned)**: For EPLB, we configure 2 redundant expert slots per layer per rank (§6.1), rebalanced only once (around step 110); shared chunked prefill 8K/16K per rank, batch 512–1536 per rank. SGLang version and CUDA graph not given. PROBE itself uses up to 3 redundant slots (more than EPLB); EPLB was excluded from the prefill comparison due to incompatibility and OOM; single node.
- **Dataset / workload**: Alpaca-zh, CodeAlpaca-20k, HumanEval, and a Repeat set that duplicates a few prompts to create extreme skew; prefill chunk 8K/16K per rank, decode batch 512–1536 per rank, averaged over the first 500 steps (§6.1–6.3). Real routing; the stress test switches from Code to Chinese.
- Hardware/models: 8×Hopper-141GB; Qwen3-235B, GPT-OSS-120B. Imbalance ratio 2.13 → 1.09; prefill 1.32×, decode 1.26×.

**12. GRACE-MoE**: [arXiv 2509.25041](https://arxiv.org/html/2509.25041v4)
- Level: X. Expert grouping + dynamic replication of hot experts + locality-aware replica routing; hierarchical sparse communication replaces all-to-all.
- **Baseline (checked against the paper)**: Tutel, MegaBlocks, vLLM, C2R, Occult (No-Prune); the method builds on MegaBlocks (PyTorch 2.5, Triton 3.1) (§6.1).
- **Baseline config (default/tuned)**: No baseline config given at all (versions, EP/TP, capacity factor all missing); only says Occult uses the No-Prune variant (§6.1). The method's r is taken at the knee of the S(r)/U(r) curve. Inter-node bandwidth is a simulated 25 Gbps; code not open source.
- **Dataset / workload**: WikiText-2-v1 (MATH, Pile-GitHub used for profiling); batch size = 256, prefill length = 128, decode length = 16, plus another setting of 512/64/32; offline batches (§6.1–6.2). Real routing.
- Hardware/models: A100-SXM4-80GB, 2 nodes × 2/4 GPUs, 25 Gbps Ethernet between nodes; OLMoE, DeepSeek-V2-Lite, Qwen3-30B-A3B. End-to-end up to 4.66×. Code not open source.

**13. Director**: [arXiv 2607.08782](https://arxiv.org/abs/2607.08782) (INFOCOM'26)
- Level: X. Predicts routing; proactively places and migrates experts online.
- **Baseline (checked against the paper)**: DeepSpeed-MoE default placement, offline placement (MoETuner-style), online reactive migration (SmartMoE/FasterMoE/FlexMoE-style), all reimplemented; the method builds on Colossal-AI, all-to-all.
- **Baseline config (default/tuned)**: Vanilla = DeepSpeed-MoE default expert placement (§VIII-B); the offline and online baselines are method categories, and reimplementation details, replica counts and precision are not given. Director runs on Colossal-AI, baselines run on DeepSpeed.
- **Dataset / workload**: Mixed prompts from MATH500, WikiText-103, LiveCodeBench; lengths not given; steady load, 5 random seeds (§VIII-B). Real routing + predictor.
- Hardware/models: RTX 4090, H200 (32 GPUs each); Mixtral, DeepSeekMoE-16B, DS-V2-Lite, Qwen3-30B-A3B. Latency reduced 11–55%.

### B. Token-level dynamic scheduling / reassignment

**14. HarMoEny**: [arXiv 2506.12417](https://arxiv.org/abs/2506.12417), [code](https://github.com/sacs-epfl/HarMoEny)
- **Baseline (checked against the paper)**: DeepSpeed-MoE (Tutel), FastMoE, FasterMoE, ExFlow (versions not given); the method is custom PyTorch (§5.1)
- **Baseline config (default/tuned)**: we use a high capacity factor to prevent DeepSpeed from dropping tokens for a fair comparison (§5.1.1); batch and versions not given. The authors themselves acknowledge that DeepSpeed pads inputs, so this comparison is not entirely fair (§5.2). FastMoE and FasterMoE are training systems; the skew is synthetic.
- **Dataset / workload**: bookcorpus, wikitext, wmt19 de-en, plus synthetic Random and Constant (§5.1.2); batch and lengths not given. Real routing, plus synthetic skew α (probability of a selected hot expert ∝ α, α=0/0.5/0.9; random 0–50% or 0–95% per batch; in the ablation, 90% of tokens go to the top 10 experts).
- Level: X, T. Generates a schedule per batch: tokens destined for overloaded GPUs are redirected to idle GPUs, which asynchronously fetch the needed experts from **host memory**, overwriting experts that have finished computing. A threshold q limits the amount moved so that fetching overlaps with compute.
- Gain: Under heavy skew, throughput +37–70%, TTFT −34–41%; GPU idle time reduced by up to 84%. Hardware 8×V100, models Switch128 / Qwen1.5-MoE; baselines are DeepSpeed, FastMoE, FasterMoE, ExFlow.
- Paper's conclusion: imbalance in expert popularity affects latency far more than all-to-all synchronization does.
- For this project: on A100, pulling weights from host over PCIe (one Qwen3-30B expert is about 9.4MB) is likely too slow within a decode step; pulling from NVLink peers is more realistic **[inference]**.

**15. Capacity-Aware Inference**: [arXiv 2503.05066](https://arxiv.org/abs/2503.05066) (ICLR'26), [code](https://github.com/CASE-Lab-UMD/Capacity-Aware-MoE)
- **Baseline (checked against the paper)**: The same model without a capacity limit (dropless), and Expert Drop; Megatron-LM DP8+EP8, all-to-all (§5.1)
- **Baseline config (default/tuned)**: The baseline is the same model with the capacity limit off (γ=∞) and Expert Drop, Megatron-LM, 8×H20, DP8+EP8, batch 8K×512 (§5.1). The method's γ was swept over 0–3, with 1.5 chosen (Appendix D). Gains come from dropping tokens (lossy).
- **Dataset / workload**: Data source for speed tests not given; batch size of 8K and a sequence length of 512, Appendix D sweeps batch 1K–8K × prompt 0.1K–4K; offline forward. Real routing. Accuracy: LM-Harness (ARC-C, BoolQ, HellaSwag, MMLU, GSM8K 5-shot, etc.), BANKING77, HumanEval, NQ-Open, etc.
- Level: X (device-level variant) or G (expert-level variant).
- Mechanism: capacity C = γ·tk/n. Token Drop discards tokens beyond capacity; Expanded Drop adds local low-load experts to the candidate set.
- Gain: Mixtral 1.85× (γ=1.5); Qwen3-MoE device-level at γ=1.0 E2E 1.31×, accuracy 75.6→74.8. Hardware 8×H20, Megatron-LM (DP8+EP8).
- Integration: Low (only changes the logic after topk). But this is a **lossy** method that changes model outputs; suitable as an "upper bound or control", not as the main approach.

**16. LLEP**: [arXiv 2601.17111](https://arxiv.org/abs/2601.17111) (ICML'26), [code](https://github.com/SalesforceAIResearch/LeastLoadedEP)
- **Baseline (checked against the paper)**: Standard EP implemented by the authors (Alg. 1, torch NCCL all-to-all + P2P), not an external system (§4)
- **Baseline config (default/tuned)**: The baseline is the authors' own naive EP (PyTorch NCCL all-to-all + per-expert GEMM), untuned; batch 32K per GPU (gpt-oss) / 16K (DeepSeek-V3, Kimi-K2) (§4). Method parameters λ=1.3, α=1, m=1024 (§5.1), ablated in §5.3. The imbalance is synthetic (30–95% of tokens into 1/4/16 experts).
- **Dataset / workload**: Layer tests use simulated routing: 32K (gpt-oss) or 16K (DeepSeek-V3, Kimi-K2) tokens per GPU, ablation sweeps 4K–64K; synthetic skew 30% to 95% of tokens evenly concentrated into 1, 4 or 16 experts; end-to-end uses Megatron-Math samples (answers generated by gpt-oss-120b), forward only (§5.2). Accuracy is only AIME'25 after SFT.
- Level: X.
- Mechanism: Each forward first collects global load. If max/mean < λ=1.3, falls back to standard EP; otherwise uses Least-Loaded Assignment, capping each GPU's load at α·mean; overflow tokens go via a2a and the corresponding expert weights are sent via P2P to the least-loaded GPU.
- Gain: gpt-oss-120b E2E 1.9×, gpt-oss-20b 2.2×; single layer 5–6× under extreme skew; peak memory reduced 4–5×. Hardware 8×H200, pure PyTorch + NCCL.
- Details worth noting (reported by the paper): with small batches or low imbalance (15–20%), weight transfer overhead can cancel the gain; in the appendix, a per-expert cuBLAS loop is faster than a fused Triton grouped GEMM with TMA.
- For this project: this is a token-level "move tokens + move weights" scheme, structurally different from allgather/RS dispatch; but the idea of "enable only above a threshold" can be borrowed directly.

**17. DeepSeek LPLB + SGLang integration**: [repo](https://github.com/deepseek-ai/LPLB), [LMSYS blog 2026-06](https://www.lmsys.org/blog/2026-06-26-waterfill-lplb)
- **Baseline (checked against the paper)**: LPLB README has no experiments; LMSYS Waterfill blog: the same SGLang build (commit a462e0f) with EPLB off / static EPLB (red0/16/32), DeepEP normal mode
- **Baseline config (default/tuned)**: LPLB README: performance improvements are still under evaluation. Waterfill blog: the same SGLang (commit a462e0f) with the feature on and off under the same placement (EPLB off / static EPLB red0/16/32), DeepSeek-V3 FP8, TP16/DP16/EP16, DeepEP normal, batch 1000, concurrency 256, max_tokens=1 (prefill only).
- **Dataset / workload**: Prompt pools from MMLU, GPQA, GSM8K (V4 uses 14,042 MMLU prompts); natural prompt lengths, max_tokens=1; batch_size=1000, concurrency=256, request_rate=inf. Real routing; static EPLB loaded from a recorded distribution. Accuracy only argued structurally, no numbers.
- Level: X, adjusted per batch (T).
- Mechanism: Connects edges between the redundant replicas generated by EPLB and solves an LP (cuSolverDx) per batch to decide which replica each token goes to, minimizing peak rank load.
- Limitations stated in the README: **balances only token counts, ignoring the nonlinear cost of grouped GEMM**; intra-node solver about 100µs; may be worse than EPLB under extreme imbalance; still in the early research stage.
- SGLang integration: PR #24515, requires `--moe-a2a-backend deepep --enable-dp-attention --ep-dispatch-algorithm lp --ep-num-redundant-experts N`. On 2×8 Hopper, gains of +0.84~+7.34%; about −1% with red0 (no replicas). The same blog also introduces Waterfill (treating shared experts as schedulable slots), with gains of +1.5~4.9%.
- For this project: depends on DeepEP, so it cannot be used directly on A100.

**18. EasyBalance**: [arXiv 2608.07964](https://arxiv.org/abs/2608.07964) (ICML'26), [code](https://github.com/yize-wu/EasyInfra)
- **Baseline (checked against the paper)**: vanilla (no cross-layer merging); EPLB as an orthogonal, stackable technique (§5.2, §5.3); the method is a custom prototype (EasyInfra repo, torch all_to_all_single)
- **Baseline config (default/tuned)**: baseline = without EasyBalance (vanilla), plus EPLB alone and stacked; 8×A800, EP=8, 16×4K tokens per GPU; only the EP-scale ablation says To ensure a fair comparison, we proportionally adjust the global batch size (§5.4.2). The method's micro-batch count of 4 and m=3 were chosen empirically. The y-axis of the latency plot starts at the attention time, which exaggerates the gap.
- **Dataset / workload**: 13 LongBench tasks (Qwen3-30B-A3B, Moonlight-16B, Qwen3-235B); 16×4K tokens per GPU (12×512 for 235B), Table 1 uses batch 128 × 4K; offline, 4 micro-batches, latency averaged over 8 runs. Real routing; EPLB placement built from LongBench routing. No decode.
- Level: X, T (cross-layer).
- Mechanism: The batch is split into 4 micro-batches that can sit at different MoE layers. Each MoE step greedily selects at least m of them (e.g. 3 of 4) to execute together and defers the rest. Loads from different layers offset each other, with no expert replication or migration needed.
- Gain: GPU under-utilization reduced 40%+; Qwen3-30B on 2wikimqa at EP8 from 0.37 to 0.21; can be stacked on top of EPLB. **Hardware 8×A800-SXM4 NVLink; models include Qwen3-30B-A3B**.
- Limitations (stated in the paper): the gain shrinks as EP grows; depends on micro-batching.
- Value: **these are the measurements closest to this project's model and hardware**: Qwen3-30B GPU under-utilization at EP8 is about 0.37.

**19. AMoE (Asynchronous EP)**: [arXiv 2505.08944](https://arxiv.org/html/2505.08944v2)
- Level: X. Removes inter-layer synchronization; per-layer token queues re-form batches on demand; attention and experts disaggregated; point-to-point NCCL sends replace all-to-all.
- **Baseline (checked against the paper)**: Modified SGLang (prefill bypassed, decode only); the method is a custom system built on vLLM model execution (§5).
- **Baseline config (default/tuned)**: We modified SGLang to bypass the prefilling stage (§5), and replaced GQA with MQA and used short sequences; the authors acknowledge that with the original GQA the two perform roughly similar, and that MQA was chosen to highlight AEP's advantage. SGLang version, CUDA graph, max running requests, all-to-all backend not given.
- **Dataset / workload**: Prefill bypassed, using a fake KV cache; uniformly random lengths: Short input 30–70 / output 70–130, Medium 50–150 / 50–250, Reasonable 100–300 / 100–500; Poisson arrivals (e.g. 150, 250 req/s) (§5). Routing is synthetic: an exponential distribution fitted to the profile of Mixtral 8x7B on Dolly, parameters not given.
- Hardware/models: 8×A100-80GB, 16×A100-40GB; modified Mixtral 8x7B. Throughput up to 2.7×. Imbalance tested in only one setting (exponential distribution fitted to the Dolly workload).

### C. Kernel level: irregular per-expert token counts

**0. Baseline: vLLM Triton `fused_moe`** ([source](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py); read on the main branch, 0.32 needs to be checked separately)
- `moe_align_block_size` first pads each expert's token count to a multiple of `BLOCK_SIZE_M` and produces `sorted_token_ids`, per-block `expert_ids`, and `num_tokens_post_padded`.
- grid = `cdiv(EM, BLOCK_M) * cdiv(N, BLOCK_N)`, where EM is an **upper bound**; inside the kernel, a block returns immediately if `pid_m*BLOCK_M >= num_tokens_post_padded`.
- Under EP, non-local experts have `expert_id == -1`: the block writes zeros and returns.
- The config (BLOCK_M/N/K, warps, stages) is chosen by `get_config(M)`, where M is the **total number of input tokens**; it looks up the tuned JSON by the nearest M and is **independent of the per-expert distribution**.
- **Not persistent, no split-K (SPLIT_K=1) or stream-K**; `GROUP_SIZE_M` only changes tile order to exploit L2.
- Implication **[inference]**: within a single GPU, most of the cross-expert imbalance is already absorbed by the tile decomposition. The remaining loss comes from three sources: (a) padding waste on cold experts; (b) a config chosen by total M is not necessarily optimal for a skewed distribution; (c) the tail of the last wave. The real bottleneck is at the X level: the rank that holds a hot expert has more tiles, and the reduce-scatter waits for it to finish.

**20. MegaBlocks**: [arXiv 2211.15841](https://arxiv.org/abs/2211.15841) (MLSys'23), [code](https://github.com/databricks/megablocks) (archived)
- **Baseline (checked against the paper)**: end-to-end: Tutel MoE in Megatron-LM (capacity factor 1/1.5/2 and dynamic capacity) and dense Megatron; kernel: cuBLAS batched matmul (§6); training
- **Baseline config (default/tuned)**: In order to find the most efficient configurations, we trained ... with capacity factors of 1×, 1.5×, and 2× (§6.2), taking the best for each model; We used the largest micro_batch_size that fit in memory for all experiments (Table 3). The kernel comparison against cuBLAS batched matmul does not mention tuning, and uses uniform routing (which favors cuBLAS). Its own 128×128 tile was chosen by sweeping CUTLASS 2.5 tile shapes (§5.1.2).
- **Dataset / workload**: kernel tests: 64 experts, top-1, hidden 512–1024, roughly 8K–65K tokens per training micro-batch, uniform distribution of tokens to experts (§6.3); training on The Pile, seq 1024, 512 sequences per batch. Accuracy is Pile validation loss.
- Level: G. Expresses MoE as block-sparse matmul, dropless, so there is no longer a choice between "drop tokens" and "padding". Training up to 40% faster than Tutel. Hardware: A100. MoEShard uses it internally.

**21. ScatterMoE**: [arXiv 2403.08245](https://arxiv.org/abs/2403.08245), [code](https://github.com/shawntan/scattermoe)
- **Baseline (checked against the paper)**: naive HuggingFace implementation, MegaBlocks (both sparse and memory-efficient variants), PyTorch implementation (version not stated) (§4); mostly single-GPU
- **Baseline config (default/tuned)**: baseline versions, block sizes and tuning are not stated (§4); because of memory, MegaBlocks used 64×4 accumulation while ScatterMoE used 128×2, and part of the training speedup comes from this. Precision not stated.
- **Dataset / workload**: unit test d_model 4096, E=32, k=4, T=61,440; training a ~1.5B Mixtral-style model, batch 256 × 2048, data not stated (§4). Routing not stated. Accuracy: Mixtral-8x7B on a set of LM Eval Harness tasks.
- Level: G. A Triton `scatter2scatter` kernel fuses gather, grouped GEMM and scatter; **only indices are padded, padding is not materialized in HBM**.
- Gains: training throughput of the 1.5B model +38.1% over MegaBlocks; inference memory is 53.6% of MegaBlocks. Single A100.
- Structurally similar to vLLM `fused_moe` (both use sorted indices + per-tile gather); usable as a reference implementation.

**22. DeepGEMM**: [repo](https://github.com/deepseek-ai/DeepGEMM)
- **Baseline (checked against the paper)**: library, no paper evaluation
- **Baseline config (default/tuned)**: DeepGEMM is a library with no paper evaluation.
- **Dataset / workload**: library, not applicable.
- Level: G. The contiguous layout requires each expert segment to be aligned to the GEMM M block, used for prefill; the masked layout uses a mask to tell the kernel the number of valid rows per expert, fits CUDA graphs and decode, and can consume DeepEP LL output directly; k-grouped is used for backward. 2026.04 added Mega MoE: dispatch, the two linears, SwiGLU and combine fused into one mega-kernel, with NVLink communication overlapped with tensor cores.
- **Supports only SM90/SM100**. For this project we only borrow the layout and API design.

**23. Static Batching of Irregular Workloads on GPUs**: [arXiv 2501.16103](https://arxiv.org/abs/2501.16103)
- **Baseline (checked against the paper)**: no comparison, only percentage of hardware peak is reported (§5)
- **Baseline config (default/tuned)**: §5 has no comparison implementation at all, only percentage of H20/H800 peak; each expert picks the best of a set of predefined tilings, selection method not stated.
- **Dataset / workload**: token sequence length equal to 4096, weights [3584, 2560], 64 experts, top-8 (§5); three hand-constructed routings: balanced, best (all tokens to the same 8 experts), worst (almost all to 8 experts, 1 token each for the other 56). No end-to-end evaluation.
- Level: G. Within a single kernel, a compressed `TilePrefix` (prefix sum of the tile count per task) plus warp vote/popcount maps thread blocks to (expert, tile); only non-empty experts are covered; each expert can use a different tiling; tokens are gathered directly through an index array.
- Scheduling: interleaves compute-bound (busy) and memory-bound (non-busy) experts in the same wave; half-interval ordering works best; optimal ordering is left as future work.
- Numbers (64 experts, top-8): H800 balanced 84.8% of peak, best 90.7%, **worst 59.4%**; H20 between 90–95%. This shows that on GPUs with high compute, the shape of the distribution significantly affects kernel efficiency.
- Hardware H800/H20, uses WGMMA, does not use TMA. Not open source, no comparison with vLLM.
- For this project: TilePrefix and busy/non-busy interleaving **do not depend on Hopper** and can be ported to an SM80 Triton kernel **[inference]**.

**24. MoEShard**: [arXiv 2503.08467](https://arxiv.org/abs/2503.08467) (EuroMLSys'25), [code](https://github.com/sacs-epfl/moe-inference)
- **Baseline (checked against the paper)**: DeepSpeed-MoE with EP enabled (version not stated) (§4.1); encoder inference
- **Baseline config (default/tuned)**: For a fair comparison, we enable expert parallelism in DeepSpeed ... We fix this parameter to min(|E|,50) to minimize token loss (§4.1); version, batch and kernel not stated. With more than 50 experts DeepSpeed drops tokens; the 6.4× comes from synthetic skewed routing.
- **Dataset / workload**: encoder TTFT on BookCorpus; batch 10–450 × seq 120 (default 250); 8–256 experts (§4.1). Routing is mainly a synthetic multinomial distribution: the top 10% of experts get extra probability α_r=0.6; real routing only appears in §4.2.
- Level: turns X into G. Each expert's W_in is split by columns and W_out by rows; every GPU holds one shard of every expert, and partial outputs are summed. Tokens for the same expert from all GPUs are concatenated and computed together, then MegaBlocks block-sparse computes all shards in one pass.
- Gains: TTFT up to 6.4× vs DeepSpeed, 4.25× for a single layer (4×A100-80GB NVLink, Switch-Base encoder).
- For this project: essentially TP for MoE (vLLM/SGLang already have TP MoE). An interesting variant is to split only hot experts; see Gap G1.

**25. Triton persistent cache-aware grouped GEMM (PyTorch blog)**: [link](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
- **Baseline (checked against the paper)**: PyTorch for-loop grouped GEMM (end-to-end), unoptimized Triton grouped GEMM (micro); training (torchtitan)
- **Baseline config (default/tuned)**: baselines are the Triton grouped GEMM without the three optimizations (own ablation) and a PyTorch for loop, configs not stated; no comparison with CUTLASS or cuBLAS.
- **Dataset / workload**: from the figures: 4 groups × m=8192 or 8 groups × m=4096, (n, k)=(4096, 7168) or (7168, 2048); end-to-end is torchtitan training of 16B DeepSeekV3 (FSDP2, 8×H100), data and seq length not stated. Routing not stated.
- Level: G. Three optimizations: a persistent loop with grid = #SM (reduces wave quantization); grouped launch ordering (L2 hit rate +60%, 1.33×); device-side dynamic creation of TMA descriptors. Up to 1.50× over baseline Triton (H100); DeepSeek-V3 16B training 1.42–2.62×.
- The blog itself notes: under EP the per-GPU token count is dynamic, which may cause Triton to recompile; this case is left as future work. It also mentions that vLLM PR #19443 is in progress.
- For this project: the TMA part is not available on A100; persistence and ordering can be ported.

**26. MonoMoE**: [arXiv 2609.04244](https://arxiv.org/abs/2609.04244)
- **Baseline (checked against the paper)**: vLLM's Triton fused_moe (called vLLM Grouped GEMM in the paper), FlashMoE-FP8; the method is integrated into vLLM, end-to-end uses TP (Qwen on one GPU, GLM/DeepSeek TP8), not EP (§4.1); version not stated
- **Baseline config (default/tuned)**: For a fair comparison, we use vLLM's shape-specific configurations tuned for optimal fused_moe performance; Both MonoMoE and the baseline execute under vLLM's CUDA-Graph decode path (§4.1). It does not say whether these are vLLM's shipped H200 configs or re-tuned. Its own 7 scheduling parameters are chosen by offline search (§3.4). Only decode, batch ≤8, synthetic routing.
- **Dataset / workload**: kernel: decode only, B=1/2/4/8 tokens, E=256, k=8, FP8, shapes from Qwen3.5-35B-A3B and others; routing synthesized from generated router logits, distribution not stated. End-to-end: vLLM's built-in fixed-shape Sonnet, 50 prompts with 1,600 input tokens, 200 generated tokens, and a 200-token shared prefix, concurrency 1/2/4/8 (§4.1); whether ignore_eos is set is not stated. Accuracy: GSM8K 5-shot, HumanEval pass@1.
- Level: G (decode). Weight-major persistent megakernel: the token tile of the whole decode step is placed in the MMA N dimension and CTAs are partitioned by expert-weight tile, avoiding the padding and multiple launches of token-major grouped GEMM when there are few tokens. Routing, top-k, quant, the two projections, activation and reduce are all fused, with warp specialization plus readiness flags for overlap.
- Gains: up to 1.54× over vLLM Triton grouped GEMM; TPOT −18.7% (H200, block-wise FP8). The paper says it has been open-sourced into FlashInfer and integrated into vLLM.
- For this project: the "tokens in the N dimension" idea also works with BF16 and A100 `mma.sync` (N can be as small as 8), and can address padding on cold experts during decode **[inference]**.

**27. ExpertPlex**: [arXiv 2607.18002](https://arxiv.org/abs/2607.18002)
- Level: G. One adaptive persistent kernel per MoE GPU that schedules grouped GEMM per tile; prefill and decode share expert weights; modifies DeepGEMM and DeepEP.
- **Baseline (checked against the paper)**: all based on SGLang (paper: Because ExpertPlex is implemented in SGLang, all baselines use SGLang-based implementations): colocated deployment, ChunkedPrefill, PD disaggregation, PDMux; communication micro-benchmark against DeepEP v1 (§7.1).
- **Baseline config (default/tuned)**: SGLang-ChunkedPrefill additionally enables chunked prefill with the best chunk size found in prior tuning (§7.1); other baseline configs not stated, versions and CUDA graph not stated; for GLM the baseline uses 16 GPUs and ExpertPlex uses 24. ExpertPlex's layout and SM budget come from a search (§6.2–6.3), so the tuning effort is not equal.
- **Dataset / workload**: kernel: GLM-5.1-FP8 grouped GEMM, decode 128 and prefill 8192 tokens; end-to-end: sample input and output lengths from ShareGPT and LooGLE, Poisson arrivals, metric is P90 goodput (§7.1). Real routing.
- Hardware/models: H800 (8–24 GPUs); MiniMax-M2.7, GLM-5.1-FP8. Goodput up to 2.01× (vs PD disaggregation). Only per-expert tile counts are modeled; no skew sweep.

**28. TritonMoE (Cross-Platform Fused MoE Dispatch in Triton)**: [arXiv 2605.23911](https://arxiv.org/html/2605.23911)
- Level: G. Triton kernel fusing route, permute, grouped GEMM (gate+up fused) and combine; blocks map to (expert, offset).
- **Baseline (checked against the paper)**: MegaBlocks dMoE, PyTorch cuBLAS per-expert loop; no comparison with vLLM fused_moe (§6 says it is not a standalone library) (§4.7).
- **Baseline config (default/tuned)**: baseline configs not stated, apparently defaults; in §4.7 MegaBlocks does not enable its grouped-GEMM extension (the author says it was unstable in their environment), so it may not be its strongest form. Its own kernel uses Triton autotune to pick BLOCK_N/BLOCK_K (§3.2).
- **Dataset / workload**: token counts 32/128/512/2048, shapes from Mixtral-8x7B/8x22B, DeepSeek-V3, Qwen2-MoE; main results use approximately uniform random inputs, skew tests use Zipf α=1.2 and 2.0 (§4.7). No end-to-end evaluation; only correctness unit tests.
- Hardware/models: single A100-80GB (MI300X only checked for correctness); shapes from Mixtral 8x7B/8x22B, Qwen2-MoE, DeepSeek-V3. Tested uniform and Zipf α=1.2/2.0: 1.18–1.31× on Mixtral, 0.70× on Qwen2-MoE at α=2.0. Single author.
- Relation to this project: the closest A100 kernel + skew study found so far, but single-GPU only and not inside an inference engine.

**29. SonicMoE**: [arXiv 2512.14080](https://arxiv.org/abs/2512.14080)
- Level: G. Grouped GEMM that overlaps IO with compute; rounds each expert's token count to a multiple of the tile size (token rounding, which changes routing).
- **Baseline (checked against the paper)**: ScatterMoE BF16 kernel, tuned DeepGEMM, plain top-K.
- **Baseline config (default/tuned)**: third-party baselines (ScatterMoE, MoMoE, MegaBlocks, Megatron GroupedMLP, etc.) have no stated tuning or versions; DeepGEMM was strengthened by the authors into DeepGEMM++ (adding their own gather/aggregation kernels). How its own GEMM configs were chosen is not stated.
- **Dataset / workload**: T=16K–131K (up to 131072 on B300), d 768–4096, E 32–256, K 2–16 (Appendix H); training a 7B MoE on FineWeb-Edu, context 4096, 64×H100. Routing is standard top-K, no skew experiments. Accuracy: validation ppl + 11 tasks.
- Hardware/models: H100, Blackwell; 7B fine-grained MoE / OLMoE scale; mainly training. Token rounding gives 1.16× kernel speedup on Hopper.

**30. EPS-MoE**: [arXiv 2410.12247](https://arxiv.org/html/2410.12247v2)
- Level: G, X. Chooses between GroupGemm and DenseGemm based on load, and pipelines computation with communication.
- **Baseline (checked against the paper)**: vLLM (TP+TP, kernels tuned), DeepSeek-V2 published throughput; the method is integrated into vLLM (§5); §4.2 explicitly does not handle load balancing.
- **Baseline config (default/tuned)**: The baseline is the TP + TP implementation of vLLM and kernels have been tuned for the best performance (§5.1), without version, batch or tile configs; the parallel layout differs from the method's; DeepSeek-V2 is compared against published numbers, not rerun.
- **Dataset / workload**: prefill only: DeepSeek-V2 seq 1K–8K, Mixtral batch 16–128 × 2K–16K, one setting each for DBRX and Arctic (§5); dataset not stated; routing not stated, §4.2 explicitly skips load balancing.
- Hardware/models: H800 (A100 used only for all2all profiling); DeepSeek-V2, Mixtral, DBRX, Arctic. Prefill throughput up to +52.4%. Only an arXiv preprint found.

**31. PyTorch: Locality-Aware Kernel Design for MoE (blog)**: [blog 2024-11](https://pytorch.org/blog/accelerating-moe-model/)
- Level: G. Applies SplitK and column-major tile ordering to the GEMM in vLLM Triton fused_moe.
- **Baseline (checked against the paper)**: vLLM Triton fused_moe kernel.
- **Baseline config (default/tuned)**: the baseline is vLLM's fused_moe Triton kernel (data-parallel decomposition), block size and config file not stated; only FP16 kernel microbenchmarks.
- **Dataset / workload**: Mixtral 8x7B FP16 decode, M (batch) 2–512; routing not stated.
- Hardware/models: A100, H100; Mixtral 8x7B decode; FP16. Kernel up to 4× on A100; end-to-end only a preliminary 70% (inconsistent expert mapping), production integration not completed.

### D. Communication–computation fusion / overlap for EP

**32. Comet**: [arXiv 2502.19811](https://arxiv.org/abs/2502.19811) (MLSys'25), code entry point is [bytedance/flux](https://github.com/bytedance/flux)
- **Baseline (checked against the paper)**: Megatron-Cutlass, Megatron-TE, FasterMoE, Tutel (all on Megatron-LM git 6dbe4c) (§5.1)
- **Baseline config (default/tuned)**: All baselines are implemented on Megatron-LM (§5.1), with the same TP/EP layout at each point, other parameters not stated; Comet's own thread-block partitioning is profiled per config and saved (§3.2.2), a step the baselines do not get.
- **Dataset / workload**: no dataset; layer configs from Mixtral 8x7B, Qwen2-MoE-2.7B, Phi-3.5-MoE, total tokens M=8192 or 16384, EP=8; skew controlled by the std of per-expert token counts, 0–0.05 (production training average 0.032) (§5.4).
- Mechanism: fine-grained overlap based on data-dependency analysis and task reordering. Thread blocks are split into communication and computation groups, and the best split is chosen at runtime from profiling results (adaptive workload assignment). Built on CUTLASS + NVSHMEM.
- Gains: 1.96× per layer, 1.71× E2E on average; hides 86.5% of communication on average. 8×H800; 1.19–1.46× on L20 (PCIe). Deployed in production at ten-thousand-GPU scale (Megatron). The paper tests uneven token distributions; Comet is still fastest, but latency rises with imbalance.
- Hardware: the paper says it is "easy to port to Ampere/Volta", but has no measurements. **Flux itself supports `--arch 80`** and provides AG+grouped GEMM (MoE layer0) and grouped GEMM+RS (MoE layer1). This maps directly onto this project's allgather/RS EP structure.
- Integration: medium-high. Requires NVSHMEM (on Slingshot it must use the libfabric transport, **not verified**).

**33. FlashMoE (formerly FlashDMoE)**: [arXiv 2506.04667](https://arxiv.org/abs/2506.04667) (NeurIPS'25), [code](https://github.com/osayamenja/FlashMoE)
- **Baseline (checked against the paper)**: Comet, FasterMoE, Megatron-CUTLASS, Megatron-TE (Megatron v0.11.0); single-layer forward only; FlashDMoE uses FP32, baselines use FP16
- **Baseline config (default/tuned)**: single layer, 8×H100, top-2, capacity factor 1.0, DDP+EP; We evaluate FlashMoE using FP32 precision whereas all baselines use FP16 (§4); at 8 GPUs Comet was removed because its results were anomalously poor.
- **Dataset / workload**: synthetic single layer (16 heads, embedding 2048, FFN 2048), up to 16K tokens per GPU, 8–128 experts at T=16K, top-2; average of 32 runs after 32 warmups. No imbalance experiments.
- Mechanism: one persistent kernel; N−1 blocks act as processors (GEMM0/GEMM1/combine); in the last block, 3 warps act as subscribers (decoding remote tile packets into tasks) and 1 warp acts as scheduler (work-conserving ready queue). NVSHMEM one-sided writes + signals; temporal buffering avoids synchronization; tile 128×64. The router is a separate kernel.
- Gains: 8×H100 single layer, SM utilization 93% vs 13.6% for DeepEP+Megatron; up to 6.4× lower latency, 5.7× throughput. Note that **FlashMoE uses FP32 while baselines use FP16**; experiments use top-2, capacity factor 1.0; **the paper has no dedicated skew experiment**; only single-layer forward is measured.
- Relation to this project: the README states **SM70+** and has a "**Multi-node (libfabric on Slingshot 11)**" section (`NVSHMEM_LIBFABRIC_PROVIDER=cxi`); README figures show up to 5.1× for Qwen-30B on a single A100 node and up to 3× for Llama4-Scout on multi-node A100 (file names contain A100). In the motivation section, Table 2 measures a2a straggler delay on 8×4 A100 (median 1.09×, p95 1.32×, training workload).
- Integration: high. Currently a research prototype, no FP8, not integrated with vLLM/SGLang, and its capacity semantics differ from dropless serving. Usable as a reference implementation of device-initiated EP on A100 + Slingshot.

**34. Triton-distributed / TileLink**: [arXiv 2504.19442](https://arxiv.org/abs/2504.19442), [TileLink arXiv 2503.20313](https://arxiv.org/abs/2503.20313) (MLSys'25), [code](https://github.com/ByteDance-Seed/Triton-distributed)
- **Baseline (checked against the paper)**: TileLink: cuBLAS+NCCL, CUTLASS+NCCL, vLLM fused GroupGEMM (single layer), end-to-end against PyTorch (§7.2); Triton-distributed: PyTorch+NCCL (TP-MoE), DeepEP (EP all-to-all)
- **Baseline config (default/tuned)**: TileLink: We use consistent parallel configurations for all the baselines (§7.1), vLLM kernel config not stated. Triton-distributed: configs not stated, PyTorch+NCCL is called a weak baseline by the authors (§4.1), the inter-node FLUX numbers are copied from the FLUX paper, and DeepEP uses IBRC instead of IBGDA with a larger buffer.
- **Dataset / workload**: TileLink: fixed shapes from Table 4 (S=8192, H 2048/4096, E 8/32, topk 2/5), end-to-end batch 4 × seq 8192; Triton-distributed: 256–2048 tokens per rank. Both are TP-MoE, routing not stated.
- Mechanism: adds OpenSHMEM-style communication primitives to Triton (lowered to NVSHMEM/ROCSHMEM), so overlap kernels such as AG+GEMM, GEMM+RS and EP a2a can be written. TileLink provides tile-centric shape/rank/channel mapping, with static or dynamic mapping.
- Gains: TileLink 1.17–20.76× over non-overlapped versions, on par with FLUX (8×H800); EP a2a 137µs vs DeepEP 182µs (32×H800, FP8).
- Hardware: the roadmap lists SM80/SM89/SM90a and AMD CDNA3, testing mostly on H800/H20/L20; **whether it was tested on A100 is not stated**.
- Integration: medium-high. Like vLLM it is Triton-based, and is the best fit for quickly prototyping "AG + fused_moe + RS" on A100 **[inference]**.

**35. DeepEP / pplx-kernels**: [DeepEP](https://github.com/deepseek-ai/DeepEP), [pplx-kernels](https://github.com/perplexityai/pplx-kernels)
- **Baseline (checked against the paper)**: library, no paper evaluation
- **Baseline config (default/tuned)**: DeepEP / pplx are libraries with no paper evaluation.
- **Dataset / workload**: library, not applicable.
- DeepEP: requires Hopper or newer. V2 unified the `EPBuffer` API and switched communication to the NCCL Gin backend (V2.5 removed NVSHMEM); added a "load-balancing primitive for dynamic redundant experts"; the community fork uccl-ep supports EFA and other NICs.
- pplx-kernels: compiled for `sm_90a`, built on NVSHMEM (supports IBGDA/IBRC/EFA); marked deprecated, moved to pplx-garden.
- For this project: **neither is usable on A100**. Only a reference for API and buffer design.

**36. MegaScale-Infer**: [arXiv 2504.02263](https://arxiv.org/abs/2504.02263)
- **Baseline (checked against the paper)**: vLLM, TensorRT-LLM (versions not stated; baselines mainly use TP, the expert part of TRT-LLM uses EP) (§7.1)
- **Baseline config (default/tuned)**: baselines are mainly TP (plus PP across nodes), BF16; versions, batch, and whether TensorRT-LLM enables EP are not stated; To ensure a fair comparison ... temporally separating their prefill and decoding phases (§7.1). The method's deployment plan comes from a search (Alg. 1), the baselines' does not; baselines run on only 1–2 nodes.
- **Dataset / workload**: a dataset from our production, median input and output length are 571 and 159 tokens (§7.1); decode measured under a 150 ms TBT constraint, prefill and decode measured separately. Real routing (§8 shows per-expert load in production).
- Attention (DP) and FFN/experts (EP) are deployed on different GPUs, with a ping-pong micro-batch pipeline. A custom M2N communication library (GPUDirect + GDRCopy, CPU-side RDMA write), 4.2× faster than NCCL. Hot experts are replicated by popularity, and greedy placement minimizes the maximum per-node compute. §8 of the paper reports significant per-expert load imbalance in production.
- Gains: per-GPU decode throughput up to 1.9×; throughput per dollar 1.7× on heterogeneous clusters. Hardware is 8×8 Ampere 80GB (A800-class) plus H20/L40S. Not open source.
- Integration: high (an architecture-level change).

### E. Measurements of imbalance

**37. LMSYS: Large-scale EP (SGLang)**: [blog 2025-05-05](https://lmsys.org/blog/2025-05-05-large-scale-ep/)
- **Baseline (checked against the paper)**: SGLang TP16×6 (DP attention), DeepSeek's published profile, simulated perfect EPLB
- **Baseline config (default/tuned)**: TP16 baseline config not stated. EPLB: For the EPLB, we adopt a distribution matching the input/output data (experimental setup); the reproduction issue #6017 gives --ep-num-redundant-experts 32, chunked prefill 524288, max-running-requests 8192/18432, cuda-graph-bs 128/256, mem-fraction 0.82–0.85. SGLang (Default) in the table means the default imbalance, not the default config.
- **Dataset / workload**: prompt source not stated; prefill 1K/2K/4K, 16,384 tokens per GPU; decode input 2K, batch 128/256; the EPLB example is 1800 input / 100 output. Real DeepSeek-V3 routing; EPLB built from data with the same distribution.
- 96×H100. balancedness = mean/max (token count as a proxy for compute time). Quote: "strong correlation between balancedness and throughput"; "As the number of GPUs (EP size) increases, the imbalance issue gets more severe".
- EPLB gives 1.49× for prefill and 2.54× for decode. Under the default distribution prefill is 50,302 tok/s/node, vs 59,337 with simulated perfect EPLB. Under imbalance, communication kernel time gets longer and more variable, leaving bubbles on the compute stream. Prefill and decode have different distributions and need separate placements.
- Limitation: only Hopper + DeepEP data.

**38. ZeRO-Prefill (skew measurement part)**: [arXiv 2605.02960](https://arxiv.org/abs/2605.02960)
- **Baseline (checked against the paper)**: native DP+EP, DP+TP, TP+EP, TP+TP, PP+PP in vLLM v0.11.0, plus the PrefillOnly scheduler ported to vLLM v0.11.0 (§8.1); prefill only
- **Baseline config (default/tuned)**: report ZeRO-Prefill's improvement over the best baseline per parallel degree (§8.1): the best of vLLM v0.11.0's 5 parallel strategies × 1/2/4/8 GPUs; everything else is vLLM default, including default chunked prefill (the authors' own Figure 3 shows it lowers MFU) (§8.4); PrefillOnly is run with max-num-seqs=1 and with a matched value.
- **Dataset / workload**: a mix of MoralStories, MMLU, BoolQ, IMDB, QuALITY, ArXiv Classification, 73.8K samples, about 37.9M tokens; plus random prompts (256×40960 to 128K×80); inputs about 50–128K, output length is fixed to 1; offline batch (§8.1). Real routing; Figure 4 shows a max/min load ratio of 16.15× for Qwen3-30B-A3B. Accuracy: 25K samples compared against stock vLLM, a 9-task production classification set.
- **Qwen3-30B-A3B on A100 + vLLM (BF16, 64K input tokens): expert max/min token ratio 16.15× (aggregated over 48 layers), and individual layers (e.g., layer 13) are more extreme**. The paper argues that the per-layer barrier amplifies routing skew into stragglers.
- The throughput loss due to imbalance is not quantified (the authors' system is 1.34–1.37× faster than the strongest baseline overall, but the imbalance share cannot be separated out). The baselines are the 5 parallel combinations natively supported by vLLM (DP+EP, etc.).
- For other measurements see #6 CRAFT (A100 + SGLang, hottest expert > 27× the mean) and #18 EasyBalance (A800, Qwen3-30B, EP8 under-utilization 0.37).

### Related work seen but not checked in detail (not in the main table)
- [SonicMoE](https://arxiv.org/abs/2512.14080) (ICLR'26): tile-aware token rounding, rounding each expert's token count to a multiple of the tile size (changes routing); targets Hopper training.
- [TritonMoE: Cross-Platform Fused MoE Dispatch in Triton](https://arxiv.org/abs/2605.23911) (single-author preprint): tested on A100 and MI300X, reaching 89–131% of MegaBlocks; the author notes "64+ experts + extreme skew" as a weakness.
- [AMoE / Asynchronous EP](https://arxiv.org/abs/2505.08944): per-layer μ-queues remove the inter-layer barrier, up to 2.7×; hardware and models not stated.
- [ExpertPlex](https://arxiv.org/abs/2607.18002): adaptive persistent kernel that schedules dynamic expert computation at tile granularity (PD share experts), goodput up to 2.01×.
- [GRACE-MoE](https://arxiv.org/abs/2509.25041), [FinDEP](https://arxiv.org/abs/2512.21487), [ELDR](https://arxiv.org/abs/2607.00466) (vLLM, routes decode requests by expert signature, TPOT −5.9 to −13.9%).

---

## 3. Gaps / opportunities: kernel-level work on A100

First, some facts and estimates for this project's setting:
- **[inference/calculation]** BF16 weights of one Qwen3-30B-A3B expert = 3×2048×768×2B ≈ 9.4 MB; all experts 128×48×9.4MB ≈ 58 GB; about 14.5 GB per GPU at EP4 and about 3.6 GB at EP16. Each additional redundant slot (one per layer) costs about 450 MB per GPU, taken directly from the KV cache on A100-40GB.
- **[inference]** With vLLM `allgather_reducescatter` (the default backend) or SGLang `--moe-a2a-backend none`, **tokens are already replicated to all ranks in the EP group after dispatch**; each rank computes only its local experts, non-local blocks write zeros, and a final reduce-scatter sums the results. So in this setting, "sending tokens to another GPU" needs no extra communication, and **only weight placement is a constraint**. The main overhead of class B methods (HarMoEny, LLEP, LPLB), moving tokens, disappears here.

**G1. Split only hot experts along the intermediate dimension, and sum the partial results with the existing reduce-scatter**
- Basis [reported in paper]: MoEShard shows that splitting an expert by columns/rows and summing the partial outputs is correct, and significantly improves latency under skew on 4×A100, but it splits all experts. CRAFT points out that fully replicating experts wastes memory and can even reduce goodput. UltraEP points out that moving weights across nodes is too costly on 4/8-GPU nodes.
- Idea **[inference]**: for the top-k hot experts identified by EPLB statistics, split the intermediate dimension (768) into s parts and place them on s GPUs **within the same node** (each part uses only 1/s of the memory). Each rank computes `down(act(gate_up_slice))` to get a partial sum. Since dispatch is already an allgather and combine is already a reduce-scatter (sum), **no new communication is needed**. At the kernel level, `expert_map` must be extended to (expert, n_offset, n_len), and the two GEMMs in `fused_moe` must support per-expert N slices. One could also decide dynamically, from the actual token counts of each step, whether a hot expert takes the split path (borrowing LLEP's λ threshold idea).
- Risk: after splitting, the N of each tile is smaller and SM utilization may drop; tile efficiency at 768/s needs to be measured.

**G2. Add imbalance-aware persistent tile scheduling to the SM80 Triton `fused_moe`**
- Basis [reported in paper/source]: vLLM `fused_moe` is not a persistent kernel, the grid uses an upper bound, the config is looked up only by total M, and SPLIT_K=1. Static Batching on H800 reaches only 59% of peak on the worst-case distribution vs 91% on the best case, and busy/non-busy interleaving helps. In the PyTorch blog, persistence + grouped ordering gives 1.33–1.5× (H100, including the TMA contribution). MonoMoE's weight-major approach is 1.54× faster than vLLM Triton on decode (H200).
- Idea **[inference]**: on SM80, (a) build on the GPU, directly from `topk_ids`, a TilePrefix that covers only local non-empty experts, avoiding launches and zero writes for -1 blocks; (b) choose a different BLOCK_M per expert (e.g., 16 for cold experts, 64/128 for hot ones), and during decode switch cold experts to a swap-AB form with "tokens in the N dimension"; (c) a persistent grid with an atomic work queue that interleaves large and small tiles as in Static Batching, to reduce the tail. None of these need TMA/wgmma.
- Measure first: on this project's real routing traces, compare per-rank `fused_moe` time against "the same total token count but uniformly distributed", to see how much room is left at the G level (possibly not much; see the inference in §2-C-0).

**G3. Fuse device-initiated AG/RS with grouped GEMM to remove the barrier's amplification of stragglers**
- Basis [reported in paper]: ZeRO-Prefill and AMoE both argue that the per-layer synchronization barrier amplifies routing skew into stragglers. Flux can build AG+grouped GEMM and grouped GEMM+RS on SM80. FlashMoE supports SM70+ and has run multi-node on Slingshot-11 via NVSHMEM libfabric. In the NCCL 2.28+ device API, LSA (intra-node load/store P2P) requires CUDA P2P between devices; the GIN documentation lists only NVIDIA CX4+ NICs, and **the documentation does not say whether GIN works on Slingshot (HPE Cassini)** ([NCCL device API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html)).
- Idea **[inference]**: within a node, use NCCL LSA or NVSHMEM for tile-granularity push-RS: a lightly loaded rank pushes partial results as soon as each tile finishes, so the tail of the heavily loaded rank overlaps with the combine on other ranks; across nodes, keep host NCCL (OFI). Combined with G1, slices of hot experts can also be pushed per tile. Prototyping is fastest with Triton-distributed (same Triton stack).
- Risk: neither FlashMoE nor Comet gives a systematic evaluation under skew with semantics matching dropless serving; this is itself a possible evaluation contribution.

**G4. Use tile count or weight bytes as the balancing objective, with a GPU-side solver that fits within a decode step**
- Basis [reported in paper]: LPLB states that it balances only token counts and ignores the nonlinear cost of GEMM; its intra-node solver takes about 100µs. UltraEP's solver takes 0.111 ms, and it argues decode is memory-bound. EPLB and CRAFT both use token count as the load metric.
- Idea **[inference]**: during decode on A100, each rank's MoE time is roughly "number of activated local experts × 9.4MB / HBM bandwidth" plus the tile count after padding, and is not linear in the total token count. One could (a) profile offline a piecewise cost model `t(n_tokens)` to replace the token-count objective of EPLB/CRAFT; (b) make per-layer, per-step decisions (e.g., in G1, whether a hot expert takes the split path or the local path) with an O(E) greedy pass in the epilogue of the router kernel (target <10µs), instead of an LP.
- Needs validation first: for Qwen3-30B on 4–16 GPUs with DP-attention, the per-rank per-expert token count distribution during decode, and the correlation between `fused_moe` time and "number of activated experts".

**G5. (The measurement itself is a gap) Quantify Qwen3-30B's imbalance loss on A100 + DP-attention + allgather EP**
- Basis [reported in paper]: existing measurements either give only token skew (ZeRO-Prefill: 16.15×, no throughput loss), or A800 EP8 under-utilization (EasyBalance: 0.37), or come from Hopper + DeepEP (LMSYS), or from DeepSeek/Kimi-scale models (CRAFT).
- Idea **[inference]**: we found no public measurement that covers "A100 + vLLM/SGLang + Qwen3-30B-A3B + EP4–16 + allgather/RS" together. Suggest three comparisons: real routing, force-balanced routing (the approach UltraEP uses as an ideal upper bound), and EPLB. Break per-layer time into three parts: max-rank compute − mean-rank compute, collective wait, and in-kernel padding. This directly shows the upper bound of each of G1–G4, and can also serve as the motivation section of a paper.

---

## 4. What baselines related work uses (checked 2026-10-29)

Read the experiments section of each paper (arXiv HTML full text, README or blog). "Not stated" means the original does not say.

### By baseline type
| Baseline type | Work (baseline as in the original) |
|---|---|
| Standard EP (all-to-all) in training/research frameworks | MegaBlocks (Tutel in Megatron-LM); Lina (DeepSpeed); ExFlow (DeepSpeed); MoETuner (Megatron-LM); Capacity-Aware (Megatron-LM, DP8+EP8); HarMoEny (DeepSpeed-Tutel, FastMoE, FasterMoE, ExFlow); Comet (Megatron-CUTLASS/TE, FasterMoE, Tutel); FlashDMoE (Comet, FasterMoE, Megatron v0.11); MoEShard (DeepSpeed-MoE); Director (DeepSpeed default placement, Colossal-AI); GRACE-MoE (Tutel, MegaBlocks, vLLM, etc.) |
| Self-written PyTorch "standard EP" | LLEP (torch NCCL all-to-all); EasyBalance (in-house prototype, torch all_to_all_single) |
| Kernel library / single GPU | ScatterMoE (MegaBlocks, HF); TritonMoE 2605.23911 (MegaBlocks, cuBLAS loop, A100); SonicMoE (ScatterMoE, DeepGEMM); PyTorch persistent grouped GEMM blog (PyTorch for loop); PyTorch locality-aware blog (vLLM Triton fused_moe, A100); TileLink (cuBLAS/CUTLASS+NCCL, vLLM fused GroupGEMM); Static Batching (no comparison, only percentage of peak) |
| vLLM | MonoMoE (vLLM Triton fused_moe, integrated into vLLM, H200, end-to-end uses TP not EP); EPS-MoE (vLLM TP, integrated into vLLM, H800); ZeRO-Prefill (five parallel schemes incl. DP+EP in vLLM v0.11.0, A100/H100/H200, prefill only); MegaFlux (vLLM 0.27.1, B200); MegaScale-Infer (vLLM, TensorRT-LLM) |
| SGLang | CRAFT (SGLang v0.4.8 + EPLB, A100-80GB, NCCL P2P); Sem-MoE (SGLang plugin, Qwen3-30B-A3B, DeepEP, GPU not stated); UltraEP (SGLang v0.5.9 + DeepEP, prefill only); Libra (SGLang v0.4.10, AllGather dispatch, H200, prefill only); PROBE (SGLang static EP + EPLB, DeepEP, Hopper); ExpertPlex (SGLang, H800); AMoE (modified SGLang, A100); LMSYS 96×H100, Waterfill/LPLB blog (SGLang + DeepEP) |
| Compares against both vLLM and SGLang | None found |

### Are baselines run with default or tuned parameters (checked 2026-10-29)
Read the experimental setup of each paper. **None of them says it swept the baseline's serving parameters** (batch, max running requests, chunked prefill, CUDA graph,
fused_moe kernel config). Most are "default" or "not stated".
- **Baseline explicitly tuned**: SmartMoE (hand-tuned FasterMoE); MonoMoE (vLLM's shape-tuned fused_moe configs, both on the CUDA graph path);
  EPS-MoE (claims kernels tuned for best performance, no details); MegaBlocks (sweeps Tutel capacity factor, largest micro-batch for each system);
  ExpertPlex (only chunk size tuned); UltraEP (optimized EPLB integration, tuned DeepEP); ZeRO-Prefill (sweeps parallel strategies and takes the best, rest default).
- **Settings aligned but not tuned**: MegaFlux (same precision, same replica budget), Lina (same communication characteristics), TileLink (same parallel config),
  HarMoEny / MoEShard (capacity factor raised to avoid dropping tokens), CRAFT / PROBE (shared chunked prefill and batch, EPLB budget stated).
- **Baseline is the method turned off**: Capacity-Aware, EasyBalance, LPLB (Waterfill blog), LLEP (in-house naive EP).
- **Default or not stated**: ExFlow, MoETuner, Sem-MoE, GRACE-MoE, Director, ScatterMoE, TritonMoE, SonicMoE, both PyTorch blogs,
  MegaScale-Infer, Comet (baseline not tuned, Comet itself profiled per config).
- **Baseline weakened or not comparable**: AMoE (modified SGLang, chose MQA to highlight its advantage), FlashDMoE (FP32 vs FP16),
  Triton-distributed (DeepEP with IBRC, FLUX numbers copied), TritonMoE (MegaBlocks without the grouped-GEMM extension),
  ScatterMoE (MegaBlocks with a smaller batch); the method itself is searched while the baseline is not: ExpertPlex, MegaScale-Infer, Comet, CRAFT (R swept).
- **For this project**: using framework default parameters for the baseline is consistent with common practice in the field; among kernel-level comparisons, only MonoMoE explicitly uses tuned vLLM fused_moe configs,
  which is the strongest baseline treatment among the kernel comparisons.

### Our workload compared with related work (checked 2026-10-29)
Ours: ShareGPT truncated to fixed input 1024 / output 512 (ignore_eos), all requests sent at once (rate=inf), 200–500 requests per GPU;
imbalance = real routing + synthetic (balanced, Zipf α 0.5/1.0/1.5); kernel tests replay per-layer routing recorded during serving, token counts 416–32768; accuracy via GSM8K.
- **Dataset**: only Sem-MoE (as prompts) and ExpertPlex (sampled lengths) use ShareGPT. Most use corpora (Pile, WikiText, enwik8, bookcorpus),
  task suites (MMLU, GSM8K, math, code, LongBench); MegaScale-Infer uses production data. We use only ShareGPT, which is **narrow**.
- **Lengths**: many papers measure only prefill (output of 1 token: Waterfill blog, ZeRO-Prefill; prefill only: UltraEP, Libra, MegaFlux end-to-end)
  or give only fixed shapes; only CRAFT (4096/256), MonoMoE (1600/200) and Sem-MoE (values not given) explicitly fix the output length, and none mentions ignore_eos.
  Our 1024/512 is stated more clearly and has a higher decode share.
- **Request sending**: rate=inf / offline batch is the norm (Waterfill blog, ZeRO-Prefill, EasyBalance, Libra, the kernel papers); serving papers use Poisson
  (CRAFT, UltraEP, Sem-MoE, ExpertPlex, AMoE). We match the former and **do not measure latency under rate-based arrivals**.
- **Source of imbalance**: almost all use real routing. Synthetic variants include Zipf (MegaFlux κ≈3/6, TritonMoE α=1.2/2.0), power-law (UltraEP, no parameters),
  hot-expert fraction (HarMoEny, LLEP, MoEShard), std (Comet), exponential fit (AMoE), hand-built extremes (Static Batching), repeated prompts (PROBE).
  We measured κ = E·Σp² (whole run, averaged over layers): natural 1.56 (1.26–2.12 across layers), zipf 0.5/1.0/1.5 give 1.45/3.98/7.05,
  hottest expert / mean 3.7, 5.3, 13.4, 15.9. zipf_1.0 and zipf_1.5 cover MegaFlux's κ≈3 and 6.
- **Kernel token scale**: ours is 416–32768, within the range of related work (TritonMoE 32–2048, MonoMoE 1–8, Static Batching 4096, Comet 8K/16K,
  FlashDMoE ≤16K, SonicMoE 16K–131K). Only we and MegaFlux (real traces binned by κ) replay per-layer routing recorded during serving at the kernel level.
- **Accuracy**: most do not measure it. Those that do: Capacity-Aware (LM-Harness, incl. GSM8K 5-shot), MonoMoE (GSM8K 5-shot, HumanEval),
  training papers (ScatterMoE, SonicMoE, MegaBlocks with ppl/tasks). Our 200 GSM8K questions are at the same level; standard 5-shot on the full set would be more robust.
- **Conclusion**: overall at the same level, and more complete than most papers in stating lengths, coverage of synthetic skew, and accuracy checks; two weaker points: only one dataset (ShareGPT);
  only saturated throughput is measured, no latency/SLO under rate-based arrivals.

### Closest to this project
- **Qwen3-30B-A3B**: Sem-MoE (SGLang), EasyBalance (A800, in-house), GRACE-MoE (A100, based on MegaBlocks), MegaFlux (real traces, B200), Director, ZeRO-Prefill (measured its skew on A100+vLLM as motivation).
- **A100 + serving engine + imbalance**: CRAFT (SGLang, A100-80GB, but it does replica placement); AMoE (modified SGLang). We found no work doing kernel-level optimization for imbalance on A100 inside vLLM/SGLang.
- **Kernel level + imbalance**: TritonMoE (single A100, Zipf skew, compared against MegaBlocks); MegaFlux (B200, inside vLLM, real skew traces); Static Batching (single H800/H20); Comet (std sweep, Megatron).
- **Dispatch method**: most use all-to-all (recently mostly DeepEP, which needs Hopper). Only Libra (SGLang) and this project (vLLM's default allgather/reduce-scatter on A100) use all-gather.

### Links
MonoMoE https://arxiv.org/html/2609.04244 ; Sem-MoE https://arxiv.org/html/2503.04398 ; CRAFT https://arxiv.org/html/2603.28768 ;
ZeRO-Prefill https://arxiv.org/html/2605.02960 ; MegaFlux https://arxiv.org/abs/2610.00671 ; TritonMoE https://arxiv.org/html/2605.23911 ;
GRACE-MoE https://arxiv.org/html/2509.25041v4 ; Libra https://github.com/SNU-ARC/Libra ; PROBE https://arxiv.org/html/2602.00509v2 ;
ExpertPlex https://arxiv.org/abs/2607.18002 ; EPS-MoE https://arxiv.org/html/2410.12247v2 ; AMoE https://arxiv.org/html/2505.08944v2 ;
UltraEP https://arxiv.org/html/2606.04101 ; Comet https://arxiv.org/html/2502.19811 ; FlashDMoE https://arxiv.org/html/2506.04667 ;
MoEShard https://arxiv.org/html/2503.08467 ; LLEP https://arxiv.org/html/2601.17111 ; EasyBalance https://arxiv.org/html/2608.07964 ;
SonicMoE https://arxiv.org/abs/2512.14080 ; Director https://arxiv.org/abs/2607.08782 ; PyTorch locality-aware blog https://pytorch.org/blog/accelerating-moe-model/

### By publication venue (added 2026-10-29)
"arXiv" means only a preprint was found, no formal publication.
- **Single GPU / kernel comparison**: MegaBlocks (MLSys'23), TileLink (MLSys'25), ScatterMoE (arXiv'24), Static Batching (arXiv'25),
  SonicMoE (arXiv'25), Triton-distributed (arXiv'25), TritonMoE (arXiv'26), the two PyTorch blogs.
- **Inference engines**: MegaScale-Infer (SIGCOMM'25, vLLM, TensorRT-LLM), CRAFT (MLSys'26, SGLang), Sem-MoE (ICLR'26, SGLang),
  Libra (ICLR'26, SGLang), MonoMoE / ZeRO-Prefill / MegaFlux / GRACE-MoE (arXiv'26, vLLM), EPS-MoE (arXiv'24, vLLM),
  UltraEP / PROBE / ExpertPlex (arXiv'26, SGLang), AMoE (arXiv'25, SGLang), LMSYS blog.
- **Training frameworks / in-house standard EP**: Lina (ATC'23), ExFlow (IPDPS'24), Comet (MLSys'25), FlashDMoE (NeurIPS'25),
  MoEShard (EuroMLSys'25 workshop), Capacity-Aware (ICLR'26), LLEP (ICML'26), EasyBalance (ICML'26), Director (INFOCOM'26),
  MoETuner (arXiv'25), HarMoEny (arXiv'25).
Sources: MegaScale-Infer SIGCOMM'25 https://chaojin0310.github.io/files/papers/SIGCOMM25-MegaScale-Infer.pdf ;
ExFlow IPDPS'24 https://par.nsf.gov/servlets/purl/10568449 ; ScatterMoE and EPS-MoE only found on arXiv.
