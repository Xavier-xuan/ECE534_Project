# MoE expert load imbalance：文献调研（面向 A100 上的 kernel 级优化）

调研日期：2026-10-27；2026-10-29 补充每篇的 baseline、baseline 是否调参、数据集/负载（总表三列、分条笔记、第 4 节），新增 11 篇已按机制归入 A–C 类。
本项目设置：Qwen3-30B-A3B（128 experts, top-8, hidden 2048, moe_intermediate 768, 48 层, BF16），vLLM 0.32 / SGLang 0.5.22，DP-attention + EP，4–16×A100-40GB（Perlmutter：节点内 4 GPU NVLink3，节点间 Slingshot-11，NCCL + AWS OFI plugin）。A100 上没有 DeepEP / DeepGEMM / FA3 / wgmma / TMA，MoE 走 Triton `fused_moe` + NCCL allgather / reduce-scatter。

说明：
- 每条都通过 WebSearch/WebFetch 打开过 arXiv 摘要页、HTML 全文或 repo 核对。数字都是作者自己报告的，未复现。
- 不均衡层次：**X** = 跨 GPU（rank 间的 straggler）；**G** = 单 GPU 内跨 expert（grouped GEMM 的 tile / padding / wave 问题）；**T** = 跨时间（step 间或 layer 间的波动）。
- "集成难度"是我自己的判断，针对的是在本项目设置（A100、allgather/RS EP）里接入 vLLM/SGLang。
- 标 **[推断]** 的是我的推断，不是论文结论。

---

## 1. 总表

| # | 工作 | Venue/年 | 层次 | 核心机制（极简） | Baseline（原文） | Baseline 配置（默认/调参） | 数据集 / 负载（性能评测） | 报告收益（设置） | 硬件 / A100 可用? | 开源 | 集成难度 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **A. Placement / replication** |
| 1 | [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB)（vLLM `--enable-eplb`，SGLang `--enable-eplb`） | repo 2025 | X, T(慢) | 按历史负载复制 hot expert，再做 bin-packing；有 hierarchical 和 global 两种 policy | 无论文评测（算法仓库）。LMSYS 96×H100 blog 用 SGLang（TP16×6 + DP attention、不开 EPLB）和模拟的完美 EPLB 对比 | 无论文评测；LMSYS blog 的 EPLB 配置见 #37 | 无论文评测（见 #37） | LMSYS：大规模下 prefill 1.49×、decode 2.54×（96×H100，DeepSeek-V3） | 纯 Python 算法，与硬件无关 | MIT | **已集成**；需确认 0.32 下能否和 allgather_RS 组合使用 |
| 2 | 训练期经典：[FasterMoE](https://github.com/thu-pacman/FasterMoE)（shadow experts）/ [FlexMoE](https://arxiv.org/abs/2304.03946) / [SmartMoE](https://www.usenix.org/conference/atc23/presentation/zhai) / [Lazarus](https://arxiv.org/abs/2407.04656) | PPoPP'22 / SIGMOD'23 / ATC'23 / arXiv'24 | X, T | 训练时动态复制或迁移 expert，或在线切换并行策略 | 未逐篇核对。据摘要：FlexMoE 对比 DeepSpeed、FasterMoE；SmartMoE 对比 FasterMoE 等；都是训练框架 | FlexMoE：同一模型超参，未调；SmartMoE：手调 FasterMoE | 训练数据（未核对） | FlexMoE 比 DeepSpeed 平均 1.70×；SmartMoE 比 FasterMoE 最高 1.88×；Lazarus 在故障场景最高 5.7× | 通用 CUDA [推断：无 Hopper 依赖] | 前三个开源 | 只作背景，不直接用于 serving |
| 3 | [Lina](https://www.usenix.org/conference/atc23/presentation/li-jiamin) | ATC'23 | X | inference 时按 expert popularity 动态分配资源，平衡 all-to-all | vanilla DeepSpeed（DeepSpeed-MoE + PyTorch 1.10、NCCL 2.10 all-to-all，DeepSpeed 版本未写）；Tutel 只用于训练对比；Ideal 均衡 gate 作上界（§7.1） | 默认（vanilla DeepSpeed），通信特性与方法一致 | Enwik8、WMT En-De；长度未写；真实路由 | p95 inference time 平均降 1.63×（A100 testbed） | A100 | 未见 | 中 |
| 4 | [ExFlow](https://arxiv.org/abs/2401.08383) | IPDPS'24 | X | 利用 inter-layer expert affinity 做 ILP placement；token 留在 expert 所在 GPU，省一次 Alltoall | DeepSpeed 的 vanilla EP（每层 2 次 Alltoall，版本未写）（§V-C）；方法本身的推理框架未写明 | 未说明 | Pile（另 C4、Dolma、Yelp）；长度未写；真实路由 | 吞吐最高 2.2×（4×A100/节点，HDR IB） | A100 | 称 "will be available" | 中高（要改 attention 位置语义） |
| 5 | [MoETuner](https://arxiv.org/abs/2502.06643) | arXiv'25 | X | 两段 ILP：先在层内聚类平衡 token 负载，再按跨层通信做 GPU 分配 | Megatron-LM 的连续 expert 放置（all-to-all，版本未写；方法是在 PyTorch 2.5.1 上改 Megatron-LM）（§5.2） | 未说明（与方法同一并行布局） | WikiText-103、MiniPile、LAMBADA、enwik8；100 个推理 step；真实路由 | E2E 9.3%（单节点）/ 17.5%（多节点），Mixtral，Megatron | H100/H200（与硬件无关） | 未见 | 中（离线生成 placement） |
| 6 | [CRAFT](https://arxiv.org/abs/2603.28768) | MLSys'26 | X | 按单层的复制收益和显存预算精细决定 replica 数，避免 EPLB 过度复制 | SGLang v0.4.8 + EPLB（BASE：只做放置；EPLB：最少复制）；dispatch 是作者用 PyTorch + NCCL P2P 写的 all-to-all，没用 DeepEP（§5.1） | 部分说明：EPLB 最少复制、默认窗口；chunked prefill 等共享 | FinePDFs、Lambada、RedPajama arXiv；输入 4096 / 输出固定 256；Poisson；真实路由 | 比 EPLB 平均 1.14×（最高 1.2×）；replica 数少约 7× | **A100-80GB**，**SGLang 0.4.8** | 未见 | 低中（替换 EPLB policy 即可） |
| 7 | [Sem-MoE](https://arxiv.org/abs/2503.04398)（原名 Speculative MoE） | ICLR'26 | X | 离线按 co-activation 聚类 expert；在线把 request 路由到 hot expert 所在的 DP rank | SGLang（版本未写）、嵌进 SGLang 的 MoETuner；方法是 SGLang 插件，DeepEP all-to-all（§4.3） | 未说明；MoETuner 是作者移植的 | MMLU、lmsys-chat-1m、ShareGPT（prompt）；固定长度（未给值）；10–175 req/s；真实路由 | 降低 a2a 通信量（具体数字见论文） | 已在 SGLang 实现 | 未见 | 中 |
| 8 | [UltraEP](https://arxiv.org/abs/2606.04101) | arXiv'26 | X, T(每 micro-batch) | 按 post-gating 的真实负载，每个 micro-batch、每层做复制；用 persistent tile-streaming kernel 搬运 expert 权重 | Megatron-LM（commit e93814b）、SGLang v0.5.9+bbe9c7e、EPLB、LPLB、EPLB++、Ideal；两边都用 DeepEP hybrid-ep v1.2.1（§8.1）；只做 prefill | 调过集成：EPLB 接入和 DeepEP 由作者优化 | Codeforces、SWE-bench、DAPO-Math、GPQA、LongBench 等；只测 prefill；Poisson；回放 SGLang 路由 trace | 达到 force-balanced 理想值的 94.3%；比不均衡 1.49×；prefill 比 SGLang 1.56× | rack-scale（64 GPU/rack），**只做 prefill** | 未见 | 高（依赖 rack 级 scale-up 带宽） |
| 9 | [MegaFlux](https://arxiv.org/abs/2610.00671) | arXiv'26 | X, G | MoE megakernel 内做运行时 hot expert 复制，复制权重的传输与计算流水 | 同一 TRT-LLM CuTeDSL MegaMoE kernel（固定放置）；Megatron-Core、UltraEP（DeepEP 2.1.0 + TE 2.9.0 grouped GEMM）；Mixture-of-Kittens 0.1.0；端到端在 vLLM 0.27.1（§4.1、§4.4） | 设置对齐但未调：同精度、同 replica 预算 | kernel：Qwen3-30B-A3B 在 PG19/InfiniteBench 上的真实路由 + Zipf（κ≈3/6）+ 均衡；端到端 160 条 LongBench-Pro，只测 prefill | 前向几何平均 1.45×，vLLM 端到端 1.13–1.26× | 8×B200 | 未核对 | — |
| 10 | [Libra](https://github.com/SNU-ARC/Libra) | ICLR'26 | X | lookahead gating 预测热 expert，按局部性复制并切分 token，与本地 MoE 计算重叠 | SGLang v0.4.10、EPLB、Lina（重实现）；AllGather dispatch（README） | 部分说明（仅仓库）：EPLB 静态、每卡 1 个冗余 | 8 个数据集（含 gsm8k、lmsys-chat-1m）；输入 1024；只测 prefill；每卡 2/4 条；真实路由 | prefill 吞吐最高 +19.2% | 8×H200；只做 prefill | 有 | — |
| 11 | [PROBE](https://arxiv.org/html/2602.00509v2) | arXiv'26 | X | 预测下一层路由，求解器规划复制和 token 分配，分阶段预取 | SGLang 静态 EP、DeepSeek EPLB（2 个冗余槽位）；DeepEP normal all-to-all（§6.1）；版本未写 | 部分说明：EPLB 每 rank 2 个冗余槽；batch、chunk 共享 | Alpaca-zh、CodeAlpaca、HumanEval、重复 prompt 集；decode 每 rank 512–1536；真实路由 | 不均衡比 2.13 → 1.09；prefill 1.32×、decode 1.26× | 8×Hopper-141GB | 未核对 | — |
| 12 | [GRACE-MoE](https://arxiv.org/html/2509.25041v4) | arXiv'26 | X | expert 分组 + 热 expert 动态复制 + 局部性感知的 replica 路由 | Tutel、MegaBlocks、vLLM、C2R、Occult；方法基于 MegaBlocks（PyTorch 2.5、Triton 3.1）（§6.1） | 未说明 | WikiText-2；batch 256、prefill 128、decode 16；离线；真实路由 | 端到端最高 4.66× | A100-SXM4-80GB，2 节点（25 Gbps 以太网）；含 Qwen3-30B-A3B | 未开源 | — |
| 13 | [Director](https://arxiv.org/abs/2607.08782) | INFOCOM'26 | X | 预测路由，在线主动放置和迁移 expert | DeepSpeed-MoE 默认放置、离线（MoETuner 式）、在线被动（SmartMoE/FasterMoE/FlexMoE 式），都是重实现；方法基于 Colossal-AI | 默认放置；其余未说明（重实现） | MATH500、WikiText-103、LiveCodeBench 混合；长度未写；真实路由 | 延迟降低 11–55% | RTX 4090、H200；含 Qwen3-30B-A3B | 未核对 | — |
| **B. Token-level 动态调度 / 重分配** |
| 14 | [HarMoEny](https://arxiv.org/abs/2506.12417) | arXiv'25 | X, T | 每个 batch 把 token 重分配给空闲 GPU，空闲 GPU 从 host 内存异步 prefetch 对应 expert | DeepSpeed-MoE（Tutel）、FastMoE、FasterMoE、ExFlow（版本未写）；方法是自研 PyTorch（§5.1） | 部分设置：DeepSpeed capacity factor 调大以免丢 token；其余未说明 | bookcorpus、wikitext、wmt19 + 合成；长度未写；真实路由 + 合成热点 α | 重度 skew 下吞吐 +37–70%，TTFT −34–41% | 8×V100（DGX-1） | [GitHub](https://github.com/sacs-epfl/HarMoEny) | 中高 |
| 15 | [Capacity-Aware Inference](https://arxiv.org/abs/2503.05066) | ICLR'26 | X/G | 给每个 expert 设 capacity，超出部分 drop，或改投本地 expert（Expanded Drop） | 同一模型不设容量上限（dropless），以及 Expert Drop；Megatron-LM DP8+EP8，all-to-all（§5.1） | 相同设置（方法关掉） | 数据未写；batch 8K × 512 前向；真实路由；准确率含 GSM8K 5-shot | Mixtral 1.85×；Qwen3-MoE 1.31×（精度 75.6→74.8）；8×H20 | 与硬件无关 | [GitHub](https://github.com/CASE-Lab-UMD/Capacity-Aware-MoE) | **低**（改 routing 即可，但是 lossy） |
| 16 | [LLEP](https://arxiv.org/abs/2601.17111) | ICML'26 | X | max/mean 超过 λ（1.3）时，把溢出 token 连同 expert 权重（P2P）转给最空闲的 GPU | 作者自己实现的标准 EP（Alg. 1，torch NCCL all-to-all + P2P），不是外部系统（§4） | 相同实现、未调（自研朴素 EP） | 层：每卡 16K/32K token、合成（30–95% token 进 1/4/16 个 expert）；端到端 Megatron-Math 前向 | gpt-oss-120b E2E 1.9×，单层最高 5–6×（8×H200，纯 PyTorch） | 与硬件无关（NCCL a2a + P2P） | [GitHub](https://github.com/SalesforceAIResearch/LeastLoadedEP) | 中 |
| 17 | [DeepSeek LPLB](https://github.com/deepseek-ai/LPLB)（+ [SGLang 集成](https://www.lmsys.org/blog/2026-06-26-waterfill-lplb)） | repo 2025 / blog 2026 | X, T(每 batch) | 在 EPLB 的 redundant replica 上，每个 batch 解一个 LP，切分 token 去向 | LPLB README 没有实验；LMSYS Waterfill blog：同一 SGLang 构建（commit a462e0f）的不开 EPLB / 静态 EPLB（red0/16/32），DeepEP normal 模式 | README 无评测；blog 是相同设置的 A/B | MMLU、GPQA、GSM8K prompt；max_tokens=1；batch 1000、并发 256、rate=inf；真实路由 | SGLang 中最高 +7.34%；没有 replica 时反而 −1% 左右（2×8 Hopper，DeepEP） | 依赖 DeepEP/NVSHMEM（实际只能 Hopper） | MIT；SGLang PR #24515 | A100 上不能直接用 |
| 18 | [EasyBalance](https://arxiv.org/abs/2608.07964) | ICML'26 | X, T(跨层) | 多个 micro-batch 停在不同层，每步贪心挑一组跨层 workload 合并执行，用其他层的负载互相抵消 | vanilla（不做跨层合并）；EPLB 作为可叠加的正交手段（§5.2、§5.3）；方法是自研原型（EasyInfra 仓库，torch all_to_all_single） | 相同设置（方法关掉）；只调了方法自己的超参 | LongBench；每卡 16×4K token；离线；真实路由 | GPU under-utilization 降 40%+；Qwen3-30B 从 0.37 降到 0.21（EP8） | **8×A800**，**Qwen3-30B-A3B** | [GitHub](https://github.com/yize-wu/EasyInfra) | 中高（要改 scheduler 和 micro-batch） |
| 19 | [AMoE（Asynchronous EP）](https://arxiv.org/html/2505.08944v2) | arXiv'25 | X | 去掉层间同步，每层 token 队列按需重组 batch，attention 与 expert 分离 | 改过的 SGLang（只跑 decode）；方法是基于 vLLM 模型执行的自研系统（§5） | 被修改（削弱）：去掉 prefill、GQA 换成 MQA；配置未说明 | 无 prefill；长度均匀随机（输出 70–500）；Poisson；合成（按 Dolly 拟合的指数分布） | 吞吐最高 2.7× | 8×A100-80GB、16×A100-40GB；改过的 Mixtral | 未核对 | — |
| **C. Kernel 级：不规则的 per-expert token 数** |
| 20 | [MegaBlocks](https://arxiv.org/abs/2211.15841) | MLSys'23 | G | 把 MoE 表达成 block-sparse matmul，dropless | 端到端：Megatron-LM 里的 Tutel MoE（capacity factor 1/1.5/2 及动态 capacity）和 dense Megatron；kernel：cuBLAS batched matmul（§6）；训练 | 部分调参：扫 Tutel capacity factor 取最好；各系统用最大 micro-batch；cuBLAS 未调 | kernel：均匀路由；训练：The Pile，seq 1024 | 训练比 Tutel 快最多 40% | A100 | [GitHub](https://github.com/databricks/megablocks)（已 archived） | 背景 |
| 21 | [ScatterMoE](https://arxiv.org/abs/2403.08245) | arXiv'24 | G | Triton `scatter2scatter`：只 pad index 不 pad embedding，gather/scatter 与 grouped GEMM 融合 | HuggingFace 朴素实现、MegaBlocks（sparse 和 memory-efficient 两种）、PyTorch 实现（版本未写）（§4）；以单卡为主 | 未说明（MegaBlocks 用了更小 batch） | kernel：T=61,440；训练 batch 256×2048，数据未写；路由未写 | 比 MegaBlocks 训练吞吐 +38%，推理显存约 54% | **A100**，Triton | [GitHub](https://github.com/shawntan/scattermoe) | 低中（与 vLLM fused_moe 思路相近） |
| 22 | [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | repo 2025–26 | G | grouped GEMM 三种 layout：contiguous（按 block M 对齐）/ masked（decode + CUDA graph）/ k-grouped；2026.04 加了 Mega MoE | 库，没有论文评测 | 库，不适用 | 库，不适用 | — | **只支持 SM90/SM100** | MIT | A100 不可用，可借鉴 layout 设计 |
| 23 | [Static Batching of Irregular Workloads](https://arxiv.org/abs/2501.16103) | arXiv'25 | G | 单 kernel：用 `TilePrefix` 前缀和在运行时把 block 映射到 (expert, tile)；每个 expert 可选不同 tiling；交错排布 busy 和 non-busy expert | 没有对比，只报占硬件峰值的百分比（§5） | 无 baseline | 4096 token、64 expert、top-8；手工的均衡/最好/最坏三种 | H800 最高 91% peak（**worst case 59%**），H20 95% | H800/H20，用了 WGMMA | 未见 | 中（思路可移植到 SM80） |
| 24 | [MoEShard](https://arxiv.org/abs/2503.08467) | EuroMLSys'25 | X→G | 每个 expert 做 TP 切分（W_in 按列，W_out 按行），每卡持有所有 expert 的分片；用 MegaBlocks block-sparse 一次算完 | DeepSpeed-MoE，开启 EP（版本未写）（§4.1）；encoder 推理 | 部分设置：EP 开、capacity factor=min(|E|,50) | BookCorpus（encoder）；batch 10–450 × 120；合成热点路由 | TTFT 比 DeepSpeed 最高 6.4×（4×A100-80GB，Switch-Base encoder） | **A100** | [GitHub](https://github.com/sacs-epfl/moe-inference) | 中（等价于 MoE TP，见 Gap G1） |
| 25 | [Triton persistent cache-aware grouped GEMM](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/) | PyTorch blog 2025-08 | G | persistent grid（=#SM）+ grouped tile ordering 提升 L2 命中 + 在 device 端建 TMA descriptor | PyTorch for 循环 grouped GEMM（端到端）、未优化的 Triton grouped GEMM（micro）；训练（torchtitan） | 未说明（自身消融 + 朴素循环） | 4 组 × 8192 或 8 组 × 4096 的 GEMM 形状；训练数据未写 | 比 baseline Triton 最高 1.50×（H100） | TMA 部分只能 Hopper；persistent 和 ordering 可移植 | torchtitan；vLLM PR #19443 | 中 |
| 26 | [MonoMoE](https://arxiv.org/abs/2609.04244) | arXiv'26 | G | weight-major persistent megakernel：token 放在 MMA 的 N 维，CTA 按 expert-weight tile 划分，避免每个 expert 都要 pad token | vLLM 的 Triton fused_moe（文中称 vLLM Grouped GEMM）、FlashMoE-FP8；方法集成进 vLLM，端到端用 TP（Qwen 单卡、GLM/DeepSeek TP8），不是 EP（§4.1）；版本未写 | 调过：vLLM 按形状 tuned 的 fused_moe 配置，同走 CUDA graph | kernel：decode 1–8 token、合成路由；端到端 vLLM Sonnet：50 条、1600 入 / 200 出；准确率 GSM8K 5-shot、HumanEval | 整个 routed-MoE 算子比 vLLM Triton grouped GEMM 最高 1.54×；TPOT −18.7%（H200，FP8） | H200 | 论文称已进 FlashInfer | 中（思路可移植） |
| 27 | [ExpertPlex](https://arxiv.org/abs/2607.18002) | arXiv'26 | G | 每张 MoE GPU 一个自适应 persistent kernel，按 tile 调度 grouped GEMM；prefill/decode 共享 expert 权重 | 全部基于 SGLang：同置部署、ChunkedPrefill、PD 分离、PDMux；通信 micro 对比 DeepEP v1（§7.1） | 部分调参：只调了 chunk size；方法的布局是搜索出来的 | 长度从 ShareGPT、LooGLE 采样；Poisson；真实路由 | goodput 最高 2.01×（对 PD 分离） | H800 | 未核对 | — |
| 28 | [TritonMoE](https://arxiv.org/html/2605.23911) | arXiv'26 | G | Triton 融合 route、permute、grouped GEMM（gate+up 融合）、combine | MegaBlocks dMoE、PyTorch cuBLAS 逐 expert 循环；没有对比 vLLM fused_moe（§4.7、§6） | 未说明，看起来是默认；MegaBlocks 没开 grouped-GEMM 扩展 | 32–2048 token；均匀 + Zipf α=1.2/2.0；无端到端 | Mixtral 上 1.18–1.31×（对 MegaBlocks）；Qwen2-MoE、α=2.0 时 0.70× | A100-80GB 单卡（MI300X 只验证正确性） | 未核对 | — |
| 29 | [SonicMoE](https://arxiv.org/abs/2512.14080) | arXiv'25 | G | IO 与计算重叠的 grouped GEMM；把每个 expert 的 token 数取整到 tile 倍数（会改路由） | ScatterMoE BF16 kernel、调优过的 DeepGEMM、普通 top-K | 第三方未说明；DeepGEMM 被作者加强（DeepGEMM++） | T=16K–131K；训练 FineWeb-Edu，ctx 4096；标准 top-K 路由 | token rounding 在 Hopper 上 kernel 1.16× | H100、Blackwell；训练 | 未核对 | — |
| 30 | [EPS-MoE](https://arxiv.org/abs/2410.12247) | arXiv'24 | G, X | 按负载在 GroupGemm 和 DenseGemm 之间选择，并流水重叠计算与通信 | vLLM（TP+TP，调过 kernel）、DeepSeek-V2 公开吞吐；方法集成进 vLLM（§5）；§4.2 明确不处理负载均衡 | 声称调过（kernel 调到最佳），无细节 | 只测 prefill，seq 1K–16K；数据未写；路由未写 | prefill 吞吐最高 +52.4% | H800（A100 只用于 all2all profiling） | 未核对 | — |
| 31 | [PyTorch locality-aware MoE kernel blog](https://pytorch.org/blog/accelerating-moe-model/) | blog 2024-11 | G | 对 vLLM Triton fused_moe 做 SplitK 和列优先的 tile 顺序 | vLLM Triton fused_moe kernel | 未说明 | Mixtral decode，M=2–512；路由未写 | kernel 在 A100 上最高 4×；端到端初步 70% | A100、H100；Mixtral decode；FP16 | — | — |
| **D. EP 的通信–计算融合 / overlap** |
| 32 | [Comet](https://arxiv.org/abs/2502.19811)（代码在 [Flux](https://github.com/bytedance/flux)） | MLSys'25 | X(间接) | 基于数据依赖的细粒度 overlap；thread block 分成通信和计算两类，按 profile 自适应分配 | Megatron-Cutlass、Megatron-TE、FasterMoE、Tutel（都在 Megatron-LM git 6dbe4c 上）（§5.1） | 同一并行布局；其余未说明；只有 Comet 自身按配置 profile | 无数据集；8192/16384 token；合成（每 expert token 数的 std 0–0.05） | 单层 1.96×，E2E 1.71×（8×H800；L20 PCIe 上 1.19–1.46×） | 论文称可移植到 Ampere；**Flux 能 build SM80**（AG+grouped GEMM、grouped GEMM+RS） | Flux Apache-2.0 | 中高 |
| 33 | [FlashMoE](https://arxiv.org/abs/2506.04667)（原 FlashDMoE） | NeurIPS'25 | X, G | dispatch + expert GEMM + combine 放进一个 persistent kernel；NVSHMEM 单边写；用 scheduler warp 按 tile 就绪顺序派发任务 | Comet、FasterMoE、Megatron-CUTLASS、Megatron-TE（Megatron v0.11.0）；只测单层前向；FlashDMoE 用 FP32、baseline 用 FP16 | capacity factor 1.0；baseline FP16、方法 FP32（不对等） | 合成单层，每卡 ≤16K token；没有不均衡实验 | 论文：8×H100 上延迟最高 6.4× 降低，吞吐 5.7×（**FlashMoE 用 FP32，baseline 用 FP16**）；README：A100 上 Qwen-30B 单层最高 5.1× | **SM70+**；README 写明在 **Slingshot-11 上用 libfabric** 测过多节点 | [GitHub](https://github.com/osayamenja/FlashMoE) | 高（研究原型，实验用了 capacity factor） |
| 34 | [Triton-distributed](https://arxiv.org/abs/2504.19442) / [TileLink](https://arxiv.org/abs/2503.20313) | arXiv'25 / MLSys'25 | X | 在 Triton 里加 OpenSHMEM 风格的通信原语，写 tile 级 overlap kernel（AG+GEMM、GEMM+RS、EP a2a） | TileLink：cuBLAS+NCCL、CUTLASS+NCCL、vLLM fused GroupGEMM（单层），端到端对比 PyTorch（§7.2）；Triton-distributed：PyTorch+NCCL（TP-MoE）、DeepEP（EP all-to-all） | TileLink：并行配置一致；Triton-distributed：未说明，部分 baseline 被承认偏弱 | 固定形状（S=8192 等），TP-MoE；路由未写 | TileLink 1.17–20.76×（8×H800）；EP a2a 137µs，DeepEP 182µs（32×H800） | 路线图列了 SM80；主要在 H800/H20 上测 | [GitHub](https://github.com/ByteDance-Seed/Triton-distributed) | 中高（和 vLLM 的 Triton 技术栈一致） |
| 35 | [DeepEP](https://github.com/deepseek-ai/DeepEP) / [pplx-kernels](https://github.com/perplexityai/pplx-kernels) | repo 2025–26 | X | NVSHMEM/IBGDA（DeepEP V2 改用 NCCL Gin）实现的 dispatch/combine | 库，没有论文评测 | 库，不适用 | 库，不适用 | pplx EP8 NVLink dispatch 约 42µs（1 token/GPU） | **Hopper+ / sm_90a**；pplx 已 deprecated，迁到 pplx-garden | 是 | A100 不可用 |
| 36 | [MegaScale-Infer](https://arxiv.org/abs/2504.02263) | SIGCOMM'25 | X | attention 和 FFN 分离部署，ping-pong micro-batch 流水线；自研 M2N 通信库；按热度复制 hot expert | vLLM、TensorRT-LLM（版本未写；baseline 主要用 TP，TRT-LLM 的 expert 部分用 EP）（§7.1） | 未说明；方法的部署方案是搜索出来的 | 生产数据，输入中位数 571 / 输出 159；decode；真实路由 | 每 GPU decode 吞吐最高 1.9×；M2N 比 NCCL 快 4.2× | Ampere（A800 类）+ H20/L40S | 未见 | 高（架构级改动） |
| **E. vLLM/SGLang 部署中对不均衡的测量** |
| 37 | [LMSYS: Large-scale EP on 96 H100](https://lmsys.org/blog/2025-05-05-large-scale-ep/) | blog 2025-05 | X | 定义 balancedness，测 EPLB 收益 | SGLang TP16×6（DP attention）、DeepSeek 公开的 profile、模拟的完美 EPLB | TP16 baseline 未说明；EPLB 用同分布数据、32 个冗余 expert | prompt 未命名；prefill 1K/2K/4K，decode 输入 2K；真实路由 | balancedness 与吞吐"强相关"；EP 越大不均衡越严重；EPLB prefill 1.49×、decode 2.54× | H100 | SGLang | — |
| 38 | [ZeRO-Prefill](https://arxiv.org/abs/2605.02960)（含 skew 测量） | arXiv'26 | X | 用异步 weight AllGather 替代每层 activation a2a，从而绕开 straggler | vLLM v0.11.0 原生的 DP+EP、DP+TP、TP+EP、TP+TP、PP+PP，并把 PrefillOnly 的 scheduler 移植到 vLLM v0.11.0（§8.1）；只做 prefill | 扫并行策略取最好；其余 vLLM 默认（含默认 chunked prefill） | 6 个数据集 73.8K 条 + 随机 prompt；输入 50–128K，输出固定 1；离线；真实路由 | **Qwen3-30B-A3B 在 A100+vLLM 上 expert max/min token 比 16.15×**（48 层汇总）；系统本身 1.34–1.37×（Qwen3-235B） | A100/H100/H200 | 未见 | — |

---

## 2. 分条笔记

### A. Placement / replication

**1. DeepSeek EPLB**：[repo](https://github.com/deepseek-ai/EPLB)；[vLLM EP 文档](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)；[SGLang EP 文档](https://docs.sglang.io/advanced_features/expert_parallelism.html)
- **Baseline（原文核对）**：无论文评测（算法仓库）。LMSYS 96×H100 blog 用 SGLang（TP16×6 + DP attention、不开 EPLB）和模拟的完美 EPLB 对比
- **Baseline 配置（默认/调参）**：仓库本身没有评测。LMSYS 96×H100 blog 的 EPLB 对比配置见 #37。
- **数据集 / 负载**：仓库没有评测；EPLB 的 LMSYS 评测负载见 #37。
- 层次：X；慢时间尺度的 T。
- 机制：根据窗口内的历史 per-expert 负载，先复制 hot expert，再把 replica 装箱到 GPU。hierarchical policy 尽量把同组 expert 放在同节点；global policy 面向 decode 和大 EP。
- vLLM：`--enable-eplb`，参数有 `window_size`（默认 1000 step）、`step_interval`（默认 3000）、`num_redundant_experts`、`log_balancedness`。vLLM 文档对 balancedness 的定义是 mean/max tokens per expert。vLLM 默认 all2all backend 是 `allgather_reducescatter`，DeepEP 相关 backend 需要 DeepEP/DeepGEMM。
- SGLang：`--moe-a2a-backend none` 是默认值，用 All-Reduce/All-Gather 做 dispatch。`pplx` 需要 sm_90a。
- 局限：只反映历史统计，抓不住 batch 内的随机波动（这正是 LPLB 要解决的）；replica 会占显存（见 CRAFT）。
- 集成：已有。**待确认**：0.32 版本中 EPLB 在 A100 + allgather_RS 下是否可用，以及 A100-40GB 上 replica 挤占 KV cache 的代价。

**2. 训练期经典（只作背景）**
- **Baseline（原文核对）**：未逐篇核对。据摘要：FlexMoE 对比 DeepSpeed、FasterMoE；SmartMoE 对比 FasterMoE 等；都是训练框架
- **Baseline 配置（默认/调参）**：FlexMoE：DeepSpeed（每卡 1 个 expert）、FasterMoE，所有超参按同一模型固定（top-2、capacity factor 1.0、aux loss 0.001）（§5.1），FasterMoE 的 shadowing 设置未说明。SmartMoE：For fairness of comparison, we manually tune hyper-parameters of FasterMoE（§7.1）；DeepSpeed 只用系统侧优化；Alpa 是按其论文推荐并行方式模拟的，没有实际运行。
- **数据集 / 负载**：训练期工作，数据集未逐篇核对。
- [FasterMoE](https://github.com/thu-pacman/FasterMoE)（PPoPP'22）：dynamic shadowing，把 hot expert 的参数广播到所有 worker，由 performance predictor 决定 shadow 哪些 expert。已合入 FastMoE。
- [FlexMoE](https://arxiv.org/abs/2304.03946)（SIGMOD'23）：训练中用启发式动态调整 expert 的复制和放置。比 DeepSpeed 平均 1.70×，比 FasterMoE 平均 1.30×。
- [SmartMoE](https://www.usenix.org/conference/atc23/presentation/zhai)（ATC'23，[code](https://github.com/zms1999/SmartMoE)）：离线生成并行策略池，在线从池中选。比 FasterMoE 最高 1.88×，最多 64 GPU。
- [Lazarus](https://arxiv.org/abs/2407.04656)（arXiv 2024，v2 2025；venue 未查到）：按热度分配 replica，同时兼顾容错恢复。故障频繁时最高 5.7×。
- 共同点：都按 iteration 粒度调整，迁移权重的代价摊在训练 step 上。serving 的 decode step 只有 ms 级，这个前提不一定成立 **[推断]**。

**3. Lina**：[ATC'23](https://www.usenix.org/conference/atc23/presentation/li-jiamin)，[arXiv](https://arxiv.org/abs/2210.17223)
- **Baseline（原文核对）**：vanilla DeepSpeed（DeepSpeed-MoE + PyTorch 1.10、NCCL 2.10 all-to-all，DeepSpeed 版本未写）；Tutel 只用于训练对比；Ideal 均衡 gate 作上界（§7.1）
- **Baseline 配置（默认/调参）**：We use the vanilla DeepSpeed as the Baseline；两边都开 hierarchical all-to-all、关 Random Token Dropping（§7.1）。DeepSpeed 版本、capacity factor、batch 未写。方法自身的 partition 30 MB、path length 3 由敏感性扫描选出（§7.2.2、§7.3.2）。
- **数据集 / 负载**：Enwik8 测试集（Transformer-XL）、WMT En-De（BERT-Large）；泛化测试用 IMDB、Twitter、WMT Fr/Ru（§7.1）。长度和请求方式未写，按测试集跑约 1000 个 batch。真实路由；Ideal 是改成均衡的 gate。没有准确率评测。
- 层次：X。inference 部分根据 expert popularity 动态分配资源，使各设备 all-to-all 的传输量和带宽占用均衡。
- 收益：p95 inference time 平均降 1.63×。A100 testbed（搜索摘要显示最多 16 A100，100Gbps IB）。基于 DeepSpeed-MoE。
- 集成：中。思路与 EPLB 类似，没有找到开源代码。

**4. ExFlow**：[arXiv 2401.08383](https://arxiv.org/abs/2401.08383)（IPDPS'24）
- **Baseline（原文核对）**：DeepSpeed 的 vanilla EP（每层 2 次 Alltoall，版本未写）（§V-C）；方法本身的推理框架未写明
- **Baseline 配置（默认/调参）**：没有 baseline 调参说明，没写 batch 和版本（§V-C）；top-1 gating、variable token capacity。方法的 profiling 样本数 1000/3000 由扫描选出（§V-G）。
- **数据集 / 负载**：Pile 的 eval 集；affinity 迁移测试用 C4、Dolma、Yelp（§V-A）。长度、请求方式未写。路由来自作者在 Pile 上训练的 GPT-MoE。没有准确率评测。
- 层次：X（主要省通信，不处理 token 负载不均。论文的 ILP 只约束每卡 expert 数相等）。
- 机制：先 AllGather 所有 request context，任何 GPU 都能就地算 attention，所以 token 算完 expert 后不必送回原 GPU，每层少一次 Alltoall。再按 inter-layer affinity 放置 expert，使 token 尽量留在本地。
- 收益：吞吐最高 2.2×，跨 GPU 路由延迟最多降 67%。硬件是 Wilkes3：**每节点 4×A100-80GB NVLink**，双轨 HDR200 IB。拓扑与 Perlmutter 很像。
- 开源：论文写 "will be available"（[YJHMITWEB/ExFlow](https://github.com/YJHMITWEB/ExFlow)），没有确认已公开。

**5. MoETuner**：[arXiv 2502.06643](https://arxiv.org/abs/2502.06643)
- **Baseline（原文核对）**：Megatron-LM 的连续 expert 放置（all-to-all，版本未写；方法是在 PyTorch 2.5.1 上改 Megatron-LM）（§5.2）
- **Baseline 配置（默认/调参）**：未说明 batch、capacity factor；baseline 和方法同一布局（8×H100 上 EP4-TP2、16×H200 上 EP4-TP4，§5.1），只有放置不同。方法用 Gurobi tolerance 0.025，未给理由。
- **数据集 / 负载**：WikiText-103、MiniPile、LAMBADA、enwik8（Mixtral-8x7B，Megatron-LM）；预热 100 step 后测 100 个推理 step，batch 未写（§5.1–5.2）。真实路由（在小子集上 profile）。
- 层次：X。第一段 ILP 在层内把 expert 聚类以平衡 token 负载；第二段 ILP 按相邻层之间的通信代价把 cluster 分到 GPU。依据是 token 在相邻层的路由有依赖关系。
- 收益：Mixtral-8x7B 在 Megatron-LM 上，E2E 9.3%（8×H100）/ 17.5%（16×H200）；tail token latency 降 36% / 27%。
- 集成：中。离线算出 expert_map，可以作为 EPLB 的替代 policy。没有开源。

**6. CRAFT**：[arXiv 2603.28768](https://arxiv.org/abs/2603.28768)（MLSys'26）
- **Baseline（原文核对）**：SGLang v0.4.8 + EPLB（BASE：只做放置；EPLB：最少复制）；dispatch 是作者用 PyTorch + NCCL P2P 写的 all-to-all，没用 DeepEP（§5.1）
- **Baseline 配置（默认/调参）**：EPLB = 每卡每层 1 个 replica 的最少复制，默认 10 分钟窗口；所有系统共享 chunked prefill 4096、DP + TP-attention + EP、NCCL P2P all-to-all、BF16。没有调参或公平性说明（§5.1）。CRAFT 自身 R=8 由扫描选出（附录 B），窗口 1200 iteration（EPLB 默认的 2 倍）。注意 EPLB 的 replica 数比 CRAFT 多 7.25–7.5 倍。
- **数据集 / 负载**：FinePDFs（德、日）、Lambada、RedPajama arXiv，以及混合出来的 SYN1–4；chunked to 4096 tokens with a fixed-size output length of 256 tokens；Poisson 到达，取 goodput 拐点（§3.1、§5.1）。真实路由（每个负载 3000 个 batch）。是否 ignore_eos 未写。
- 层次：X。
- 关键观测（论文报告）：EPLB 过度复制，超过约 16 个 replica 后 balancedness 几乎不再提升；某些层 hottest expert 的负载超过平均值 27×；EPLB replica 使 KV cache 缩小 19–75%，在 6 节点 Kimi-K2 上 goodput 反而**低于不复制**；集群越大，不均衡越严重。
- 机制：在显存预算内，按单层的复制收益决定每层 replica 数。
- 收益：比 EPLB 平均 1.14×（最高 1.2×），replica 数少约 7×。**硬件 p4de（8×A100-80GB/节点，EFA），框架 SGLang v0.4.8**，模型 DeepSeek-R1 / Kimi-K2。
- 对本项目：A100-40GB 显存更紧，"replica 和 KV cache 抢显存"的问题会更明显 **[推断]**。

**7. Sem-MoE（Speculative MoE → Semantic Parallelism）**：[arXiv 2503.04398](https://arxiv.org/abs/2503.04398)（ICLR'26）
- **Baseline（原文核对）**：SGLang（版本未写）、嵌进 SGLang 的 MoETuner；方法是 SGLang 插件，DeepEP all-to-all（§4.3）
- **Baseline 配置（默认/调参）**：SGLang 版本、TP/DP、batch、CUDA graph、chunked prefill 都未写；MoETuner 是作者移植进 SGLang 的（§4.3）。方法的 θ 等参数未给。GPU 型号未写；2.78× 来自 baseline 队列饱和；图 5a 有模拟的 baseline。
- **数据集 / 负载**：MMLU、lmsys-chat-1m、ShareGPT-Vicuna-unfiltered（只用 prompt）；we set the input length and output length fixed，但没给数值，Attn-TP 输入 256/512/1024；Attn-DP 10–175 req/s，Attn-TP 1 req/s（§4.2–4.4）。真实路由，20% 数据做 profile、80% 做请求。没有准确率评测。
- 层次：X。离线按 co-activation 对 expert 聚类和放置；在 Attention-DP 配置下把 request 路由到它可能激活的 expert 所在的 rank（inter-request）；在 Attention-TP 配置下做 token reshuffle（intra-request）。
- 已集成进 SGLang（论文自述），没找到公开 repo。
- 注意：它的目标是降低 a2a 通信量。在 allgather/RS 这类 dispatch 下，token 本来就广播到所有 rank，这个收益是否还存在要打个问号 **[推断]**。

**8. UltraEP**：[arXiv 2606.04101](https://arxiv.org/abs/2606.04101)
- **Baseline（原文核对）**：Megatron-LM（commit e93814b）、SGLang v0.5.9+bbe9c7e、EPLB、LPLB、EPLB++、Ideal；两边都用 DeepEP hybrid-ep v1.2.1（§8.1）；只做 prefill
- **Baseline 配置（默认/调参）**：We optimize its integration into SGLang and Megatron-LM on RSNs for negligible balancing overhead（§8.1）；We tune DeepEP for expert transfer（§8.5）；EPLB 每 50 个 prefill step 重排。EPLB 冗余槽数未写。方法参数（u_min=1024、β=1.01 等）未给理由。只测 prefill TTFT。
- **数据集 / 负载**：Codeforces、SWE-bench、DAPO-Math-17K、GPQA、OpenScience，以及加了 LongBench 的 Mixed；长度从几百到几万 token，只测 prefill TTFT；Poisson 到达（§8.1–8.2）。路由：录下 SGLang 满载下的完整路由 trace 回放；图 15 的模拟用 power-law，参数未写。
- 层次：X，并且每个 micro-batch、每层都重新平衡（T）。
- 机制：quota-driven planner 根据 post-gating 的真实负载出计划（solver 只占 1 个 SM，0.111 ms）；用 persistent tile-streaming kernel 把 expert 权重按 tile 推到 replica 所在 GPU；用 relay fan-out 分散热点流量。
- 收益：达到 force-balanced 理想吞吐的 94.3%；rank 间不均衡从 1.30–4.01 降到 1.01–1.04；serving prefill 比 SGLang 1.56×。
- 局限：依赖 rack-scale scale-up 带宽（64 GPU/rack）。论文明确说 4/8 GPU 节点上跨节点搬权重"prohibitively expensive"，并认为 decode 是 memory-bound，平衡的主要对象是 prefill。没有开源。

**9. MegaFlux**：[arXiv 2610.00671](https://arxiv.org/abs/2610.00671)
- 层次：X、G。在 MoE megakernel 内做运行时 hot expert 复制，token 按 tile 对齐成块，复制权重的传输与计算流水。
- **Baseline（原文核对）**：同一 TRT-LLM CuTeDSL MegaMoE kernel（固定放置）；Megatron-Core、UltraEP（DeepEP 2.1.0 + TE 2.9.0 grouped GEMM）；Mixture-of-Kittens 0.1.0；端到端在 vLLM 0.27.1（§4.1、§4.4）。
- **Baseline 配置（默认/调参）**：For a fair comparison, we implement a BF16 variant of MegaFlux and evaluate three other baselines in BF16；MegaFlux and UltraEP use the same replica budget（§4.4）；MoK 未修改。但主结果是 MXFP4/FP8 对比不复制，没有和 EPLB 比。方法参数 25% 余量、β=128、λ=12 固定。
- **数据集 / 负载**：kernel：Qwen3-30B-A3B 在 PG19 和 InfiniteBench retrieval 上的真实路由、OLMoE 训练数据，每 rank 1K–64K token，按 κ 分档，另加 Zipf（α 调到 κ≈3 或 6）和均衡（κ=1）；端到端 160 条 LongBench-Pro prompt（DeepSeek-V4-Pro、vLLM），只测到每条请求出第一个 token（§2.2、§4.1、§4.6）。只做数值正确性检查。
- 硬件/模型：8×B200；DeepSeek-V4-Pro 端到端，合成 7168/2048 top-8 形状。用 κ 指标和 Zipf（κ≈3/6）以及真实 trace（含 Qwen3-30B-A3B）测不均衡。
- 收益：前向几何平均 1.45×，vLLM 端到端 1.13–1.26×。只在 Blackwell 上。

**10. Libra**：[GitHub](https://github.com/SNU-ARC/Libra)，[ICLR'26 poster](https://iclr.cc/virtual/2026/poster/10009029)（ICLR'26）
- 层次：X。lookahead gating 预测热 expert，按局部性复制并切分 token，与本地 MoE 计算重叠。
- **Baseline（原文核对）**：SGLang v0.4.10、EPLB、Lina（重实现）；dispatch 是 AllGather（README）。
- **Baseline 配置（默认/调参）**：只能从仓库（README、REPRODUCE.md）看：TP=DP=EP=8 + DP attention，8×H200；EPLB 静态放 8 个冗余热 expert（每卡 1 个），用同数据集前 1.6M token 统计；Lina 是作者重实现。论文 PDF 被 OpenReview 拦截，未读到。Libra 每卡最多 N 个额外 expert，EPLB 每卡每层 1 个，预算可能不对等。
- **数据集 / 负载**：（仓库 README / REPRODUCE.md）bookcorpus、codeforces、deepseek_prover、fineweb、gsm8k、hellaswag、humanevalplus、lmsys_chat_1m；INPUT_LEN=1024 的拼接文本，只测 prefill；每卡 2 或 4 条请求，每个数据集 25 或 12 个 iteration。真实路由（记录 token→expert 表后回放）。论文 PDF 未读到。
- 硬件/模型：8×H200；Qwen3-235B-A22B、GLM-4.5；只做 prefill。prefill 吞吐最高 +19.2%。OpenReview PDF 打不开，细节来自 README。

**11. PROBE**：[arXiv 2602.00509](https://arxiv.org/html/2602.00509v2)
- 层次：X。预测下一层路由，求解器规划复制和 token 分配，分阶段预取。
- **Baseline（原文核对）**：SGLang 静态 EP（文中称 the standard EP baseline）、DeepSeek EPLB（2 个冗余槽位）；DeepEP normal all-to-all（§6.1）；版本未写。
- **Baseline 配置（默认/调参）**：For EPLB, we configure 2 redundant expert slots per layer per rank（§6.1），只重排一次（约第 110 步）；共享 chunked prefill 8K/16K per rank、每 rank batch 512–1536。SGLang 版本、CUDA graph 未写。PROBE 自身最多 3 个冗余（比 EPLB 多）；EPLB 因不兼容和 OOM 没参与 prefill 对比；单节点。
- **数据集 / 负载**：Alpaca-zh、CodeAlpaca-20k、HumanEval，以及复制少量 prompt 造成极端倾斜的 Repeat 集；prefill chunk 每 rank 8K/16K，decode 每 rank batch 512–1536，取前 500 步平均（§6.1–6.3）。真实路由；压力测试从 Code 切到 Chinese。
- 硬件/模型：8×Hopper-141GB；Qwen3-235B、GPT-OSS-120B。不均衡比 2.13 → 1.09；prefill 1.32×、decode 1.26×。

**12. GRACE-MoE**：[arXiv 2509.25041](https://arxiv.org/html/2509.25041v4)
- 层次：X。expert 分组 + 热 expert 动态复制 + 局部性感知的 replica 路由，分层稀疏通信代替 all-to-all。
- **Baseline（原文核对）**：Tutel、MegaBlocks、vLLM、C2R、Occult（No-Prune）；方法基于 MegaBlocks（PyTorch 2.5、Triton 3.1）（§6.1）。
- **Baseline 配置（默认/调参）**：没有任何 baseline 配置说明（版本、EP/TP、capacity factor 都未写），只说 Occult 用 No-Prune 变体（§6.1）。方法的 r 取 S(r)/U(r) 曲线拐点。节点间带宽是模拟的 25 Gbps；代码未开源。
- **数据集 / 负载**：WikiText-2-v1（MATH、Pile-GitHub 用于 profile）；batch size = 256, prefill length = 128, decode length = 16，另一组 512/64/32；离线 batch（§6.1–6.2）。真实路由。
- 硬件/模型：A100-SXM4-80GB，2 节点 × 2/4 卡，节点间 25 Gbps 以太网；OLMoE、DeepSeek-V2-Lite、Qwen3-30B-A3B。端到端最高 4.66×。代码未开源。

**13. Director**：[arXiv 2607.08782](https://arxiv.org/abs/2607.08782)（INFOCOM'26）
- 层次：X。预测路由，在线主动放置和迁移 expert。
- **Baseline（原文核对）**：DeepSpeed-MoE 默认放置、离线放置（MoETuner 式）、在线被动迁移（SmartMoE/FasterMoE/FlexMoE 式），都是重实现；方法基于 Colossal-AI，all-to-all。
- **Baseline 配置（默认/调参）**：Vanilla = DeepSpeed-MoE 默认 expert 放置（§VIII-B）；离线、在线两类 baseline 是方法类别，重实现细节、replica 数、精度未写。Director 跑在 Colossal-AI，baseline 跑在 DeepSpeed。
- **数据集 / 负载**：MATH500、WikiText-103、LiveCodeBench 混合 prompt；长度未写；steady load，5 个随机种子（§VIII-B）。真实路由 + 预测器。
- 硬件/模型：RTX 4090、H200（各 32 卡）；Mixtral、DeepSeekMoE-16B、DS-V2-Lite、Qwen3-30B-A3B。延迟降低 11–55%。

### B. Token-level 动态调度 / 重分配

**14. HarMoEny**：[arXiv 2506.12417](https://arxiv.org/abs/2506.12417)，[code](https://github.com/sacs-epfl/HarMoEny)
- **Baseline（原文核对）**：DeepSpeed-MoE（Tutel）、FastMoE、FasterMoE、ExFlow（版本未写）；方法是自研 PyTorch（§5.1）
- **Baseline 配置（默认/调参）**：we use a high capacity factor to prevent DeepSpeed from dropping tokens for a fair comparison（§5.1.1）；batch、版本未写。作者自己承认 DeepSpeed 会 pad 输入，this comparison is not entirely fair（§5.2）。FastMoE、FasterMoE 是训练系统；skew 是合成的。
- **数据集 / 负载**：bookcorpus、wikitext、wmt19 de-en，以及合成的 Random、Constant（§5.1.2）；batch 和长度未写。真实路由，另加合成倾斜 α（选中的热 expert 概率 ∝ α，α=0/0.5/0.9；每 batch 随机 0–50% 或 0–95%；消融里 90% token 进前 10 个 expert）。
- 层次：X、T。每个 batch 生成调度：发往过载 GPU 的 token 改发给空闲 GPU，空闲 GPU 从 **host 内存**异步拉取所需 expert，覆盖已算完的 expert。用阈值 q 限制搬运量，使拉取能与计算 overlap。
- 收益：重度 skew 下吞吐 +37–70%，TTFT −34–41%；GPU 空闲时间最多降 84%。硬件 8×V100，模型 Switch128 / Qwen1.5-MoE；baseline 是 DeepSpeed、FastMoE、FasterMoE、ExFlow。
- 论文结论：expert popularity 不均衡对 latency 的影响远大于 all-to-all 同步的影响。
- 对本项目：A100 通过 PCIe 从 host 拉权重（Qwen3-30B 一个 expert 约 9.4MB）在 decode step 里很可能来不及，改为 NVLink peer 拉取更现实 **[推断]**。

**15. Capacity-Aware Inference**：[arXiv 2503.05066](https://arxiv.org/abs/2503.05066)（ICLR'26），[code](https://github.com/CASE-Lab-UMD/Capacity-Aware-MoE)
- **Baseline（原文核对）**：同一模型不设容量上限（dropless），以及 Expert Drop；Megatron-LM DP8+EP8，all-to-all（§5.1）
- **Baseline 配置（默认/调参）**：baseline 就是关掉容量限制的同一模型（γ=∞）和 Expert Drop，Megatron-LM、8×H20、DP8+EP8、batch 8K×512（§5.1）。方法的 γ 扫了 0–3，选 1.5（附录 D）。收益来自丢 token（有损）。
- **数据集 / 负载**：速度测试的数据来源未写；batch size of 8K and a sequence length of 512，附录 D 扫 batch 1K–8K × prompt 0.1K–4K；离线前向。真实路由。准确率：LM-Harness（ARC-C、BoolQ、HellaSwag、MMLU、GSM8K 5-shot 等）、BANKING77、HumanEval、NQ-Open 等。
- 层次：X（device-level 变体）或 G（expert-level 变体）。
- 机制：capacity C = γ·tk/n。Token Drop 丢弃超出 capacity 的 token；Expanded Drop 把本地低负载 expert 加入候选集合。
- 收益：Mixtral 1.85×（γ=1.5）；Qwen3-MoE device-level γ=1.0 时 E2E 1.31×，精度 75.6→74.8。硬件 8×H20，Megatron-LM（DP8+EP8）。
- 集成：低（只改 topk 之后的逻辑）。但这是 **lossy** 的方法，会改变模型输出，适合作为"上界或对照"，不适合当主方案。

**16. LLEP**：[arXiv 2601.17111](https://arxiv.org/abs/2601.17111)（ICML'26），[code](https://github.com/SalesforceAIResearch/LeastLoadedEP)
- **Baseline（原文核对）**：作者自己实现的标准 EP（Alg. 1，torch NCCL all-to-all + P2P），不是外部系统（§4）
- **Baseline 配置（默认/调参）**：baseline 是作者自己的朴素 EP（PyTorch NCCL all-to-all + 逐 expert GEMM），未调；batch 每卡 32K（gpt-oss）/16K（DeepSeek-V3、Kimi-K2）（§4）。方法参数 λ=1.3、α=1、m=1024（§5.1），在 §5.3 做了消融。不均衡是合成的（30–95% token 进 1/4/16 个 expert）。
- **数据集 / 负载**：层测试用模拟路由：每卡 32K（gpt-oss）或 16K（DeepSeek-V3、Kimi-K2）token，消融扫 4K–64K；合成倾斜 30% to 95% of tokens evenly concentrated into 1, 4 or 16 experts；端到端用 Megatron-Math 样本（gpt-oss-120b 生成的回答）只做前向（§5.2）。准确率只有 SFT 后的 AIME'25。
- 层次：X。
- 机制：每次 forward 先统计全局负载。max/mean < λ=1.3 时退回标准 EP；否则用 Least-Loaded Assignment，把每卡负载限制在 α·平均值，溢出的 token 走 a2a，对应的 expert 权重走 P2P 发给最空闲的 GPU。
- 收益：gpt-oss-120b E2E 1.9×，gpt-oss-20b 2.2×；单层在极端 skew 下 5–6×；峰值显存降 4–5×。硬件 8×H200，纯 PyTorch + NCCL。
- 值得注意的细节（论文报告）：batch 小或不均衡程度低（15–20%）时，权重传输开销可能抵消收益；附录中逐 expert 的 cuBLAS 循环比带 TMA 的融合 Triton grouped GEMM 还快。
- 对本项目：这是"搬 token + 搬权重"的 token-level 方案，与 allgather/RS 的 dispatch 结构不同；但"超过阈值才启用"的思路可以直接借用。

**17. DeepSeek LPLB + SGLang 集成**：[repo](https://github.com/deepseek-ai/LPLB)，[LMSYS blog 2026-06](https://www.lmsys.org/blog/2026-06-26-waterfill-lplb)
- **Baseline（原文核对）**：LPLB README 没有实验；LMSYS Waterfill blog：同一 SGLang 构建（commit a462e0f）的不开 EPLB / 静态 EPLB（red0/16/32），DeepEP normal 模式
- **Baseline 配置（默认/调参）**：LPLB README：performance improvements are still under evaluation。Waterfill blog：同一 SGLang（commit a462e0f）在相同放置下开关该功能（不开 EPLB / 静态 EPLB red0/16/32），DeepSeek-V3 FP8、TP16/DP16/EP16、DeepEP normal、batch 1000、并发 256、max_tokens=1（只测 prefill）。
- **数据集 / 负载**：MMLU、GPQA、GSM8K 的 prompt 池（V4 用 14,042 条 MMLU）；prompt 自然长度，max_tokens=1；batch_size=1000, concurrency=256, request_rate=inf。真实路由；静态 EPLB 从记录的分布加载。准确率只有结构性论证，没有数字。
- 层次：X，每个 batch 调整（T）。
- 机制：在 EPLB 生成的 redundant replica 之间连边，每个 batch 解一个 LP（cuSolverDx），决定 token 分给哪个 replica，使峰值 rank 负载最小。
- README 自述的局限：**只平衡 token 数，不考虑 grouped GEMM 的非线性代价**；节点内 solver 约 100µs；极端不均衡时可能不如 EPLB；仍处于 early research 阶段。
- SGLang 集成：PR #24515，需要 `--moe-a2a-backend deepep --enable-dp-attention --ep-dispatch-algorithm lp --ep-num-redundant-experts N`。在 2×8 Hopper 上提升 +0.84~+7.34%，red0（无 replica）时 −1% 左右。同一篇 blog 还介绍了 Waterfill（把 shared expert 当作可调度的 slot），提升 +1.5~4.9%。
- 对本项目：依赖 DeepEP，在 A100 上无法直接使用。

**18. EasyBalance**：[arXiv 2608.07964](https://arxiv.org/abs/2608.07964)（ICML'26），[code](https://github.com/yize-wu/EasyInfra)
- **Baseline（原文核对）**：vanilla（不做跨层合并）；EPLB 作为可叠加的正交手段（§5.2、§5.3）；方法是自研原型（EasyInfra 仓库，torch all_to_all_single）
- **Baseline 配置（默认/调参）**：baseline = 不加 EasyBalance（vanilla），以及 EPLB 单独和叠加；8×A800、EP=8、每卡 16×4K token；只有 EP 规模消融里写了 To ensure a fair comparison, we proportionally adjust the global batch size（§5.4.2）。方法的 micro-batch 数 4、m=3 由经验选出。延迟图 y 轴从 attention 时间起，放大了差距。
- **数据集 / 负载**：LongBench 的 13 个任务（Qwen3-30B-A3B、Moonlight-16B、Qwen3-235B）；每卡 16×4K token（235B 为 12×512），表 1 用 batch 128 × 4K；离线，4 个 micro-batch，延迟取 8 次平均。真实路由；EPLB 的放置用 LongBench 路由构建。没有 decode。
- 层次：X、T（跨层）。
- 机制：batch 切成 4 个 micro-batch，它们可以处在不同 MoE 层。每个 MoE step 贪心选至少 m 个（例如 4 选 3）一起执行，其余推迟。不同层的负载互相抵消，不需要复制或迁移 expert。
- 收益：GPU under-utilization 降 40%+；Qwen3-30B 在 2wikimqa、EP8 下从 0.37 降到 0.21；可以叠加在 EPLB 之上。**硬件 8×A800-SXM4 NVLink；模型包括 Qwen3-30B-A3B**。
- 局限（论文自述）：EP 越大收益越小；依赖 micro-batching。
- 价值：**这是与本项目模型和硬件最接近的测量数据**：EP8 下 Qwen3-30B 的 GPU under-utilization 约 0.37。

**19. AMoE（Asynchronous EP）**：[arXiv 2505.08944](https://arxiv.org/html/2505.08944v2)
- 层次：X。去掉层间同步，每层 token 队列按需重组 batch，attention 与 expert 分离，点对点 NCCL 发送代替 all-to-all。
- **Baseline（原文核对）**：改过的 SGLang（绕过 prefill，只跑 decode）；方法是基于 vLLM 模型执行的自研系统（§5）。
- **Baseline 配置（默认/调参）**：We modified SGLang to bypass the prefilling stage（§5），并把 GQA 换成 MQA、短序列；作者承认用原来的 GQA 时两者性能 roughly similar，选 MQA 是为了 highlight AEP's advantage。SGLang 版本、CUDA graph、max running requests、all-to-all 后端未写。
- **数据集 / 负载**：绕过 prefill，用假的 KV cache；长度均匀随机：Short 输入 30–70 / 输出 70–130，Medium 50–150 / 50–250，Reasonable 100–300 / 100–500；Poisson 到达（如 150、250 req/s）（§5）。路由是合成的：按 Mixtral 8x7B 在 Dolly 上的 profile 拟合的指数分布，参数未写。
- 硬件/模型：8×A100-80GB、16×A100-40GB；改过的 Mixtral 8x7B。吞吐最高 2.7×。不均衡只测了一种设置（按 Dolly 负载拟合的指数分布）。

### C. Kernel 级：不规则的 per-expert token 数

**0. 基线：vLLM Triton `fused_moe`**（[源码](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py)，读的是 main 分支，0.32 需自行核对）
- `moe_align_block_size` 先把每个 expert 的 token 数 pad 到 `BLOCK_SIZE_M` 的倍数，生成 `sorted_token_ids`、per-block 的 `expert_ids` 和 `num_tokens_post_padded`。
- grid = `cdiv(EM, BLOCK_M) * cdiv(N, BLOCK_N)`，EM 是一个**上界**；kernel 内检查 `pid_m*BLOCK_M >= num_tokens_post_padded` 后直接 return。
- EP 下非本地 expert 的 `expert_id == -1`：该 block 写零后 return。
- config（BLOCK_M/N/K、warps、stages）由 `get_config(M)` 决定，M 是**输入 token 总数**，按最接近的 M 查调优 JSON，**与 per-expert 分布无关**。
- **非 persistent，没有 split-K（SPLIT_K=1）或 stream-K**；`GROUP_SIZE_M` 只改变 tile 顺序以利用 L2。
- 含义 **[推断]**：单 GPU 内跨 expert 的不均衡大部分已被 tile 分解吸收，剩下的损失来自三处：(a) 冷 expert 的 padding 浪费；(b) 按总 M 选的 config 对 skewed 分布不一定最优；(c) 最后一个 wave 的 tail。真正的瓶颈是 X 层：拿到 hot expert 的 rank 有更多 tile，而 reduce-scatter 要等它算完。

**20. MegaBlocks**：[arXiv 2211.15841](https://arxiv.org/abs/2211.15841)（MLSys'23），[code](https://github.com/databricks/megablocks)（已 archived）
- **Baseline（原文核对）**：端到端：Megatron-LM 里的 Tutel MoE（capacity factor 1/1.5/2 及动态 capacity）和 dense Megatron；kernel：cuBLAS batched matmul（§6）；训练
- **Baseline 配置（默认/调参）**：In order to find the most efficient configurations, we trained ... with capacity factors of 1×, 1.5×, and 2×（§6.2），每个模型取最好的；We used the largest micro_batch_size that fit in memory for all experiments（表 3）。kernel 对比 cuBLAS batched matmul 没说调参，而且用均匀路由（对 cuBLAS 有利）。自身 tile 128×128 由扫 CUTLASS 2.5 的 tile 形状选出（§5.1.2）。
- **数据集 / 负载**：kernel 测试：64 expert、top-1、hidden 512–1024，按训练 micro-batch 约 8K–65K token，uniform distribution of tokens to experts（§6.3）；训练用 The Pile，seq 1024、每 batch 512 条。准确率是 Pile 验证 loss。
- 层次：G。把 MoE 表达为 block-sparse matmul，dropless，不再在"drop token"和"padding"之间二选一。训练比 Tutel 快最多 40%。硬件 A100。MoEShard 内部用的就是它。

**21. ScatterMoE**：[arXiv 2403.08245](https://arxiv.org/abs/2403.08245)，[code](https://github.com/shawntan/scattermoe)
- **Baseline（原文核对）**：HuggingFace 朴素实现、MegaBlocks（sparse 和 memory-efficient 两种）、PyTorch 实现（版本未写）（§4）；以单卡为主
- **Baseline 配置（默认/调参）**：没写 baseline 版本、block size 或调参（§4）；MegaBlocks 因显存用了 64×4 累积，ScatterMoE 用 128×2，训练提速部分来自这一点。精度未写。
- **数据集 / 负载**：单元测试 d_model 4096、E=32、k=4、T=61,440；训练约 1.5B 的 Mixtral 式模型，batch 256 × 2048，数据未写（§4）。路由未写。准确率：Mixtral-8x7B 在 LM Eval Harness 上的一组任务。
- 层次：G。Triton `scatter2scatter` 把 gather、grouped GEMM、scatter 融合；**只 pad index，不在 HBM 中 materialize padding**。
- 收益：1.5B 模型训练吞吐比 MegaBlocks +38.1%；推理显存是 MegaBlocks 的 53.6%。单张 A100。
- 与 vLLM `fused_moe` 结构相近（都是 sorted index + 按 tile gather），可作为对照实现。

**22. DeepGEMM**：[repo](https://github.com/deepseek-ai/DeepGEMM)
- **Baseline（原文核对）**：库，没有论文评测
- **Baseline 配置（默认/调参）**：DeepGEMM 是库，没有论文评测。
- **数据集 / 负载**：库，不适用。
- 层次：G。contiguous layout 要求每个 expert 段按 GEMM 的 M block 对齐，用于 prefill；masked layout 由 mask 告诉 kernel 每个 expert 的有效行数，适配 CUDA graph 和 decode，可以直接接 DeepEP LL 的输出；k-grouped 用于 backward。2026.04 增加 Mega MoE：dispatch、两个 linear、SwiGLU、combine 融合成一个 mega-kernel，NVLink 通信与 tensor core overlap。
- **只支持 SM90/SM100**。对本项目只借鉴 layout 和 API 设计。

**23. Static Batching of Irregular Workloads on GPUs**：[arXiv 2501.16103](https://arxiv.org/abs/2501.16103)
- **Baseline（原文核对）**：没有对比，只报占硬件峰值的百分比（§5）
- **Baseline 配置（默认/调参）**：§5 没有任何对比实现，只报占 H20/H800 峰值的百分比；每个 expert 从预定义 tiling 里选最好的，选法未写。
- **数据集 / 负载**：token sequence length equal to 4096，权重 [3584, 2560]，64 expert、top-8（§5）；路由是手工构造的三种：均衡、最好（全部进同 8 个 expert）、最坏（几乎全部进 8 个，其余 56 个各 1 个 token）。没有端到端。
- 层次：G。单 kernel 内用压缩的 `TilePrefix`（每个 task 的 tile 数前缀和）加 warp vote/popcount，把 thread block 映射到 (expert, tile)；只覆盖非空 expert；每个 expert 可选不同 tiling；token 通过 index 数组直接 gather。
- 调度：把 compute-bound（busy）和 memory-bound（non-busy）expert 交错放在同一个 wave，half-interval ordering 效果最好；最优排序留作 future work。
- 数字（64 experts, top-8）：H800 balanced 84.8% peak，best 90.7%，**worst 59.4%**；H20 在 90–95% 之间。说明在算力强的卡上，分布形状会显著影响 kernel 效率。
- 硬件 H800/H20，用了 WGMMA，没有用 TMA。没有开源，没有与 vLLM 对比。
- 对本项目：TilePrefix 和 busy/non-busy 交错**不依赖 Hopper**，可移植到 SM80 的 Triton kernel **[推断]**。

**24. MoEShard**：[arXiv 2503.08467](https://arxiv.org/abs/2503.08467)（EuroMLSys'25），[code](https://github.com/sacs-epfl/moe-inference)
- **Baseline（原文核对）**：DeepSpeed-MoE，开启 EP（版本未写）（§4.1）；encoder 推理
- **Baseline 配置（默认/调参）**：For a fair comparison, we enable expert parallelism in DeepSpeed ... We fix this parameter to min(|E|,50) to minimize token loss（§4.1）；版本、batch、kernel 未写。超过 50 个 expert 时 DeepSpeed 会丢 token；6.4× 来自合成的倾斜路由。
- **数据集 / 负载**：BookCorpus 上的 encoder TTFT；batch 10–450 × seq 120（默认 250）；8–256 个 expert（§4.1）。路由主要是合成的多项分布：前 10% expert 额外概率 α_r=0.6；真实路由只在 §4.2 出现。
- 层次：把 X 转成 G。每个 expert 的 W_in 按列切、W_out 按行切，每张卡持有所有 expert 的一个分片，partial output 求和。同一 expert 来自各卡的 token 拼接后一起算，再用 MegaBlocks block-sparse 一次算完所有分片。
- 收益：TTFT 比 DeepSpeed 最高 6.4×，单层 4.25×（4×A100-80GB NVLink，Switch-Base encoder）。
- 对本项目：本质上是 MoE 的 TP（vLLM/SGLang 已有 TP MoE）。有意思的变体是只切 hot expert，见 Gap G1。

**25. Triton persistent cache-aware grouped GEMM（PyTorch blog）**：[link](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
- **Baseline（原文核对）**：PyTorch for 循环 grouped GEMM（端到端）、未优化的 Triton grouped GEMM（micro）；训练（torchtitan）
- **Baseline 配置（默认/调参）**：baseline 是不带三项优化的 Triton grouped GEMM（自身消融）和 PyTorch for 循环，配置未写；没有和 CUTLASS、cuBLAS 比。
- **数据集 / 负载**：从图上看：4 组 × m=8192 或 8 组 × m=4096，(n, k)=(4096, 7168) 或 (7168, 2048)；端到端是 torchtitan 训练 16B DeepSeekV3（FSDP2，8×H100），数据和 seq 长度未写。路由未写。
- 层次：G。三个优化：grid = #SM 的 persistent 循环（减轻 wave quantization）；grouped launch ordering（L2 命中率 +60%，1.33×）；device 端动态创建 TMA descriptor。比 baseline Triton 最高 1.50×（H100）；DeepSeek-V3 16B 训练 1.42–2.62×。
- 博客自述：EP 下 per-GPU token 数是动态的，Triton 可能因此重编译，这个场景留作 future work。另提到 vLLM PR #19443 正在进行。
- 对本项目：TMA 部分在 A100 上不可用；persistent 和 ordering 可以移植。

**26. MonoMoE**：[arXiv 2609.04244](https://arxiv.org/abs/2609.04244)
- **Baseline（原文核对）**：vLLM 的 Triton fused_moe（文中称 vLLM Grouped GEMM）、FlashMoE-FP8；方法集成进 vLLM，端到端用 TP（Qwen 单卡、GLM/DeepSeek TP8），不是 EP（§4.1）；版本未写
- **Baseline 配置（默认/调参）**：For a fair comparison, we use vLLM's shape-specific configurations tuned for optimal fused_moe performance；Both MonoMoE and the baseline execute under vLLM's CUDA-Graph decode path（§4.1）。没说是 vLLM 自带的 H200 配置还是重新调的。自身用离线搜索选 7 个调度参数（§3.4）。只测 decode、batch≤8、合成路由。
- **数据集 / 负载**：kernel：只测 decode，B=1/2/4/8 token，E=256、k=8、FP8，形状取自 Qwen3.5-35B-A3B 等；路由由生成的 router logits 合成，分布未写。端到端：vLLM 自带的固定形状 Sonnet，50 prompts with 1,600 input tokens, 200 generated tokens, and a 200-token shared prefix，并发 1/2/4/8（§4.1）；是否 ignore_eos 未写。准确率：GSM8K 5-shot、HumanEval pass@1。
- 层次：G（decode）。weight-major persistent megakernel：把整个 decode step 的 token tile 放在 MMA 的 N 维，CTA 按 expert-weight tile 划分，避免 token-major grouped GEMM 在 token 很少时的 padding 和多次 launch。routing、top-k、quant、两个 projection、act、reduce 全部融合，用 warp specialization 加 readiness flag 做 overlap。
- 收益：比 vLLM Triton grouped GEMM 最高 1.54×；TPOT −18.7%（H200，block-wise FP8）。论文称已开源进 FlashInfer，并已集成到 vLLM。
- 对本项目：BF16 加 A100 `mma.sync` 也可以用 "token 放 N 维" 的思路（N 最小可以到 8），用来解决 decode 时冷 expert 的 padding 问题 **[推断]**。

**27. ExpertPlex**：[arXiv 2607.18002](https://arxiv.org/abs/2607.18002)
- 层次：G。每张 MoE GPU 一个自适应 persistent kernel，按 tile 调度 grouped GEMM；prefill 和 decode 共享 expert 权重；改了 DeepGEMM 和 DeepEP。
- **Baseline（原文核对）**：全部基于 SGLang（文中：Because ExpertPlex is implemented in SGLang, all baselines use SGLang-based implementations）：同置部署、ChunkedPrefill、PD 分离、PDMux；通信 micro 对比 DeepEP v1（§7.1）。
- **Baseline 配置（默认/调参）**：SGLang-ChunkedPrefill additionally enables chunked prefill with the best chunk size found in prior tuning（§7.1）；其它 baseline 配置未写，版本和 CUDA graph 未写；GLM 的 baseline 用 16 卡、ExpertPlex 用 24 卡。ExpertPlex 的布局和 SM 预算由搜索得到（§6.2–6.3），搜索力度不对等。
- **数据集 / 负载**：kernel：GLM-5.1-FP8 的 grouped GEMM，decode 128、prefill 8192 token；端到端 sample input and output lengths from ShareGPT and LooGLE，Poisson 到达，指标是 P90 goodput（§7.1）。真实路由。
- 硬件/模型：H800（8–24 卡）；MiniMax-M2.7、GLM-5.1-FP8。goodput 最高 2.01×（对 PD 分离）。只建模了 per-expert tile 数，没有 skew sweep。

**28. TritonMoE（Cross-Platform Fused MoE Dispatch in Triton）**：[arXiv 2605.23911](https://arxiv.org/html/2605.23911)
- 层次：G。Triton 融合 route、permute、grouped GEMM（gate+up 融合）、combine；block 映射到 (expert, offset)。
- **Baseline（原文核对）**：MegaBlocks dMoE、PyTorch cuBLAS 逐 expert 循环；没有对比 vLLM fused_moe（§6 称它不是独立库）（§4.7）。
- **Baseline 配置（默认/调参）**：baseline 配置未写，看起来是默认；§4.7 中 MegaBlocks 没开它的 grouped-GEMM 扩展（作者说在其环境里不稳定），可能不是最强形态。自身 kernel 用 Triton autotune 选 BLOCK_N/BLOCK_K（§3.2）。
- **数据集 / 负载**：token 数 32/128/512/2048，形状取自 Mixtral-8x7B/8x22B、DeepSeek-V3、Qwen2-MoE；主结果是近似均匀的随机输入，倾斜测试用 Zipf α=1.2 和 2.0（§4.7）。没有端到端；只有正确性单元测试。
- 硬件/模型：A100-80GB 单卡（MI300X 只验证正确性）；Mixtral 8x7B/8x22B、Qwen2-MoE、DeepSeek-V3 的形状。测了 uniform 和 Zipf α=1.2/2.0：Mixtral 上 1.18–1.31×，Qwen2-MoE、α=2.0 时 0.70×。单作者。
- 与本项目：目前找到的最接近的 A100 kernel + skew 研究，但只是单卡、不在推理引擎里。

**29. SonicMoE**：[arXiv 2512.14080](https://arxiv.org/abs/2512.14080)
- 层次：G。IO 与计算重叠的 grouped GEMM；把每个 expert 的 token 数取整到 tile 倍数（token rounding，会改路由）。
- **Baseline（原文核对）**：ScatterMoE BF16 kernel、调优过的 DeepGEMM、普通 top-K。
- **Baseline 配置（默认/调参）**：第三方 baseline（ScatterMoE、MoMoE、MegaBlocks、Megatron GroupedMLP 等）没写调参和版本；DeepGEMM 被作者加强成 DeepGEMM++（加了自己的 gather/aggregation kernel）。自身 GEMM 配置的选法未写。
- **数据集 / 负载**：T=16K–131K（B300 最高 131072），d 768–4096、E 32–256、K 2–16（附录 H）；训练 7B MoE，FineWeb-Edu，context 4096，64×H100。路由是标准 top-K，没有倾斜实验。准确率：验证 ppl + 11 个任务。
- 硬件/模型：H100、Blackwell；7B 细粒度 MoE / OLMoE 规模；以训练为主。token rounding 在 Hopper 上 kernel 1.16×。

**30. EPS-MoE**：[arXiv 2410.12247](https://arxiv.org/html/2410.12247v2)
- 层次：G、X。按负载在 GroupGemm 和 DenseGemm 之间选择，并流水重叠计算与通信。
- **Baseline（原文核对）**：vLLM（TP+TP，调过 kernel）、DeepSeek-V2 公开吞吐；方法集成进 vLLM（§5）；§4.2 明确不处理负载均衡。
- **Baseline 配置（默认/调参）**：The baseline is the TP + TP implementation of vLLM and kernels have been tuned for the best performance（§5.1），没给版本、batch、tile 配置；并行布局与方法不同；DeepSeek-V2 是和公开数字比，没重跑。
- **数据集 / 负载**：只测 prefill：DeepSeek-V2 seq 1K–8K，Mixtral batch 16–128 × 2K–16K，DBRX、Arctic 各一组（§5）；数据集未写；路由未写，§4.2 明确跳过负载均衡。
- 硬件/模型：H800（A100 只用于 all2all profiling）；DeepSeek-V2、Mixtral、DBRX、Arctic。prefill 吞吐最高 +52.4%。只查到 arXiv 预印本。

**31. PyTorch：Locality-Aware Kernel Design for MoE（blog）**：[blog 2024-11](https://pytorch.org/blog/accelerating-moe-model/)
- 层次：G。对 vLLM Triton fused_moe 的 GEMM 做 SplitK 和列优先的 tile 顺序。
- **Baseline（原文核对）**：vLLM Triton fused_moe kernel。
- **Baseline 配置（默认/调参）**：baseline 是 vLLM 的 fused_moe Triton kernel（数据并行分解），block size 和配置文件未写；只有 FP16 kernel 微测。
- **数据集 / 负载**：Mixtral 8x7B FP16 decode，M（batch）2–512；路由未写。
- 硬件/模型：A100、H100；Mixtral 8x7B decode；FP16。kernel 在 A100 上最高 4×；端到端只有初步 70%（expert mapping 不一致），未完成生产集成。

### D. EP 的通信–计算融合 / overlap

**32. Comet**：[arXiv 2502.19811](https://arxiv.org/abs/2502.19811)（MLSys'25），代码入口是 [bytedance/flux](https://github.com/bytedance/flux)
- **Baseline（原文核对）**：Megatron-Cutlass、Megatron-TE、FasterMoE、Tutel（都在 Megatron-LM git 6dbe4c 上）（§5.1）
- **Baseline 配置（默认/调参）**：All baselines are implemented on Megatron-LM（§5.1），每个点用相同的 TP/EP 布局，其它参数未写；Comet 自身的线程块划分按配置 profile 后保存（§3.2.2），baseline 没有这一步。
- **数据集 / 负载**：没有数据集；层配置取自 Mixtral 8x7B、Qwen2-MoE-2.7B、Phi-3.5-MoE，总 token M=8192 或 16384，EP=8；倾斜用每 expert token 数的 std 0–0.05 控制（生产训练平均 0.032）（§5.4）。
- 机制：基于数据依赖分析和任务重排做细粒度 overlap。thread block 分成通信和计算两类，按 profile 结果在运行时选最佳划分（adaptive workload assignment）。基于 CUTLASS + NVSHMEM。
- 收益：单层 1.96×，E2E 平均 1.71×；平均隐藏 86.5% 的通信。8×H800；在 L20（PCIe）上 1.19–1.46×。已在万卡级生产环境部署（Megatron）。论文测了 token 分布不均的情况，Comet 仍然最快，但延迟随不均衡上升。
- 硬件：论文说"易移植到 Ampere/Volta"，但没有实测。**Flux 本身支持 `--arch 80`**，提供 AG+grouped GEMM（MoE layer0）和 grouped GEMM+RS（MoE layer1）。这正好对应本项目的 allgather/RS EP 结构。
- 集成：中高。需要 NVSHMEM（Slingshot 上要走 libfabric transport，**未验证**）。

**33. FlashMoE（原 FlashDMoE）**：[arXiv 2506.04667](https://arxiv.org/abs/2506.04667)（NeurIPS'25），[code](https://github.com/osayamenja/FlashMoE)
- **Baseline（原文核对）**：Comet、FasterMoE、Megatron-CUTLASS、Megatron-TE（Megatron v0.11.0）；只测单层前向；FlashDMoE 用 FP32、baseline 用 FP16
- **Baseline 配置（默认/调参）**：单层、8×H100、top-2、capacity factor 1.0、DDP+EP；We evaluate FlashMoE using FP32 precision whereas all baselines use FP16（§4）；8 卡时 Comet 因结果异常差被去掉。
- **数据集 / 负载**：合成单层（16 heads、embedding 2048、FFN 2048），每卡 token 最多 16K，T=16K 时 8–128 个 expert，top-2；32 次预热后取 32 次平均。没有不均衡实验。
- 机制：一个 persistent kernel，N−1 个 block 做 processor（GEMM0/GEMM1/combine），最后一个 block 里 3 个 warp 做 subscriber（把远端 tile 包解码成任务），1 个 warp 做 scheduler（work-conserving ready queue）。NVSHMEM 单边写 + signal；temporal buffering 免同步；tile 128×64。router 是单独的 kernel。
- 收益：8×H100 单层，SM 利用率 93% vs DeepEP+Megatron 13.6%；延迟最高 6.4× 降低，吞吐 5.7×。注意 **FlashMoE 用 FP32 而 baseline 用 FP16**；实验用 top-2、capacity factor 1.0；**论文没有专门的 skew 实验**；只测单层 forward。
- 与本项目的关联：README 写明 **SM70+**，并有 "**Multi-node (libfabric on Slingshot 11)**"（`NVSHMEM_LIBFABRIC_PROVIDER=cxi`）章节；README 图中 A100 单节点 Qwen-30B 最高 5.1×，多节点 A100 Llama4-Scout 最高 3×（文件名含 A100）。论文动机部分 Table 2 在 8×4 A100 上测了 a2a straggler delay（median 1.09×，p95 1.32×，训练负载）。
- 集成：高。目前是研究原型，没有 FP8，没有接入 vLLM/SGLang，而且 capacity 语义与 dropless serving 不同。可以作为 A100 + Slingshot 上 device-initiated EP 的参考实现。

**34. Triton-distributed / TileLink**：[arXiv 2504.19442](https://arxiv.org/abs/2504.19442)，[TileLink arXiv 2503.20313](https://arxiv.org/abs/2503.20313)（MLSys'25），[code](https://github.com/ByteDance-Seed/Triton-distributed)
- **Baseline（原文核对）**：TileLink：cuBLAS+NCCL、CUTLASS+NCCL、vLLM fused GroupGEMM（单层），端到端对比 PyTorch（§7.2）；Triton-distributed：PyTorch+NCCL（TP-MoE）、DeepEP（EP all-to-all）
- **Baseline 配置（默认/调参）**：TileLink：We use consistent parallel configurations for all the baselines（§7.1），vLLM kernel 配置未写。Triton-distributed：配置未写，PyTorch+NCCL 被作者称为 a weak baseline（§4.1），节点间 FLUX 数字是从 FLUX 论文抄的，DeepEP 用 IBRC 而非 IBGDA 且 buffer 更大。
- **数据集 / 负载**：TileLink：表 4 的固定形状（S=8192、H 2048/4096、E 8/32、topk 2/5），端到端 batch 4 × seq 8192；Triton-distributed：每 rank 256–2048 token。都是 TP-MoE，路由未写。
- 机制：在 Triton 中加入 OpenSHMEM 风格的通信原语（lowering 到 NVSHMEM/ROCSHMEM），可以写 AG+GEMM、GEMM+RS、EP a2a 等 overlap kernel。TileLink 提供 tile-centric 的 shape/rank/channel mapping，支持静态或动态 mapping。
- 收益：TileLink 比非 overlap 版本 1.17–20.76×，与 FLUX 相当（8×H800）；EP a2a 137µs，DeepEP 182µs（32×H800，FP8）。
- 硬件：路线图列出 SM80/SM89/SM90a 和 AMD CDNA3，主要在 H800/H20/L20 上测试；**是否在 A100 上测过没有写明**。
- 集成：中高。和 vLLM 一样基于 Triton，最适合在 A100 上快速写 "AG + fused_moe + RS" 的原型 **[推断]**。

**35. DeepEP / pplx-kernels**：[DeepEP](https://github.com/deepseek-ai/DeepEP)，[pplx-kernels](https://github.com/perplexityai/pplx-kernels)
- **Baseline（原文核对）**：库，没有论文评测
- **Baseline 配置（默认/调参）**：DeepEP / pplx 是库，没有论文评测。
- **数据集 / 负载**：库，不适用。
- DeepEP：要求 Hopper 或更新。V2 统一了 `EPBuffer` API，通信改用 NCCL Gin 后端（V2.5 移除了 NVSHMEM）；新增了"动态 redundant expert 的 load-balancing primitive"；社区 fork uccl-ep 支持 EFA 等 NIC。
- pplx-kernels：用 `sm_90a` 编译，基于 NVSHMEM（支持 IBGDA/IBRC/EFA）；已标记 deprecated，迁到 pplx-garden。
- 对本项目：**A100 上都不可用**。只作为 API 和 buffer 设计的参考。

**36. MegaScale-Infer**：[arXiv 2504.02263](https://arxiv.org/abs/2504.02263)
- **Baseline（原文核对）**：vLLM、TensorRT-LLM（版本未写；baseline 主要用 TP，TRT-LLM 的 expert 部分用 EP）（§7.1）
- **Baseline 配置（默认/调参）**：baseline 主要是 TP（跨节点加 PP）、BF16，版本、batch、TensorRT-LLM 是否开 EP 都未写；To ensure a fair comparison ... temporally separating their prefill and decoding phases（§7.1）。方法的部署方案由搜索得到（Alg. 1），baseline 没有；baseline 只在 1–2 个节点上跑。
- **数据集 / 负载**：a dataset from our production，median input and output length are 571 and 159 tokens（§7.1）；decode 在 150 ms TBT 约束下测，prefill 和 decode 分开测。真实路由（§8 给出生产中的 expert 负载）。
- attention（DP）和 FFN/expert（EP）部署在不同 GPU 上，ping-pong micro-batch 流水线。自研 M2N 通信库（GPUDirect + GDRCopy，CPU 端 RDMA write），比 NCCL 快 4.2×。按热度复制 hot expert，用贪心放置最小化节点最大计算量。论文 §8 报告生产环境 per-expert 负载显著不均。
- 收益：每 GPU decode 吞吐最高 1.9×；异构集群每美元吞吐 1.7×。硬件为 8×8 Ampere 80GB（A800 类）以及 H20/L40S。没有开源。
- 集成：高（属于架构级改动）。

### E. 对不均衡的测量

**37. LMSYS: Large-scale EP（SGLang）**：[blog 2025-05-05](https://lmsys.org/blog/2025-05-05-large-scale-ep/)
- **Baseline（原文核对）**：SGLang TP16×6（DP attention）、DeepSeek 公开的 profile、模拟的完美 EPLB
- **Baseline 配置（默认/调参）**：TP16 baseline 配置未写。EPLB：For the EPLB, we adopt a distribution matching the input/output data（实验设置），复现 issue #6017 给出 --ep-num-redundant-experts 32、chunked prefill 524288、max-running-requests 8192/18432、cuda-graph-bs 128/256、mem-fraction 0.82–0.85。表中的 SGLang (Default) 指默认不均衡，不是默认配置。
- **数据集 / 负载**：prompt 来源未写；prefill 1K/2K/4K，每卡 16,384 token；decode 输入 2K，batch 128/256；EPLB 例子是 1800 输入 / 100 输出。DeepSeek-V3 真实路由；EPLB 用分布相同的数据构建。
- 96×H100。balancedness = mean/max（以 token 数作为计算时间的代理）。原文："strong correlation between balancedness and throughput"；"As the number of GPUs (EP size) increases, the imbalance issue gets more severe"。
- EPLB 带来 prefill 1.49×、decode 2.54×。默认分布下 prefill 50,302 tok/s/node，模拟完美 EPLB 为 59,337。不均衡时通信 kernel 时间变长、方差变大，在计算流上留下 bubble。prefill 和 decode 的分布不同，需要分别 placement。
- 局限：只有 Hopper + DeepEP 的数据。

**38. ZeRO-Prefill（skew 测量部分）**：[arXiv 2605.02960](https://arxiv.org/abs/2605.02960)
- **Baseline（原文核对）**：vLLM v0.11.0 原生的 DP+EP、DP+TP、TP+EP、TP+TP、PP+PP，并把 PrefillOnly 的 scheduler 移植到 vLLM v0.11.0（§8.1）；只做 prefill
- **Baseline 配置（默认/调参）**：report ZeRO-Prefill's improvement over the best baseline per parallel degree（§8.1）：vLLM v0.11.0 的 5 种并行策略 × 1/2/4/8 卡取最好；其余是 vLLM 默认，包括默认 chunked prefill（作者自己的图 3 显示它会降低 MFU）（§8.4）；PrefillOnly 用 max-num-seqs=1 和匹配值两种。
- **数据集 / 负载**：MoralStories、MMLU、BoolQ、IMDB、QuALITY、ArXiv Classification 混合，73.8K 条、约 37.9M token；另有随机 prompt（256×40960 到 128K×80）；输入约 50–128K，output length is fixed to 1；离线 batch（§8.1）。真实路由；图 4 是 Qwen3-30B-A3B 的 max/min 负载 16.15×。准确率：25K 样本对比原版 vLLM，9 任务生产分类集。
- **Qwen3-30B-A3B 在 A100 + vLLM 上（BF16，64K input tokens）：expert max/min token 比 16.15×（48 层汇总），单层（如 layer 13）更极端**。论文认为每层的 barrier 把 routing skew 放大成 straggler。
- 没有量化不均衡造成的吞吐损失（作者的系统整体比最强 baseline 快 1.34–1.37×，但无法拆出不均衡那一部分）。baseline 是 vLLM 原生支持的 5 种并行组合（DP+EP 等）。
- 其他测量数据见 #6 CRAFT（A100 + SGLang，hottest expert > 27× 平均）和 #18 EasyBalance（A800，Qwen3-30B，EP8 under-utilization 0.37）。

### 只看到、未详细核对的相关工作（不计入主表）
- [SonicMoE](https://arxiv.org/abs/2512.14080)（ICLR'26）：tile-aware token rounding，把每个 expert 的 token 数取整到 tile 倍数（会改变 routing），面向 Hopper 训练。
- [TritonMoE: Cross-Platform Fused MoE Dispatch in Triton](https://arxiv.org/abs/2605.23911)（单作者预印本）：在 A100 和 MI300X 上测试，达到 MegaBlocks 的 89–131%；作者指出"64+ experts + 极端 skew"是弱项。
- [AMoE / Asynchronous EP](https://arxiv.org/abs/2505.08944)：per-layer μ-queue 去掉层间 barrier，最高 2.7×；硬件和模型没有写明。
- [ExpertPlex](https://arxiv.org/abs/2607.18002)：adaptive persistent kernel，以 tile 粒度调度动态 expert 计算（PD 共享 expert），goodput 最高 2.01×。
- [GRACE-MoE](https://arxiv.org/abs/2509.25041)、[FinDEP](https://arxiv.org/abs/2512.21487)、[ELDR](https://arxiv.org/abs/2607.00466)（vLLM，按 expert signature 路由 decode request，TPOT −5.9~13.9%）。

---

## 3. Gaps / opportunities：A100 上的 kernel 级工作

先列几个本项目设置下的事实和估算：
- **[推断/计算]** Qwen3-30B-A3B 单个 expert 的 BF16 权重 = 3×2048×768×2B ≈ 9.4 MB；全部 expert 128×48×9.4MB ≈ 58 GB；EP4 时每卡约 14.5 GB，EP16 时约 3.6 GB。每加一个 redundant slot（每层一个），每卡多占约 450 MB，这部分直接从 A100-40GB 的 KV cache 里扣。
- **[推断]** 在 vLLM `allgather_reducescatter`（默认 backend）或 SGLang `--moe-a2a-backend none` 下，**token 在 dispatch 后已经复制到 EP 组内所有 rank**，每个 rank 只算本地 expert，非本地 block 写零，最后由 reduce-scatter 求和。所以在这个设置里，"把 token 发给别的 GPU"不需要额外通信，**只有权重的位置是约束**。B 类方法（HarMoEny、LLEP、LPLB）的主要开销（搬 token）在这里被免掉了。

**G1. 只对 hot expert 按中间维切分，切分后的部分和由现有的 reduce-scatter 求和**
- 依据 [论文报告]：MoEShard 证明按列/行切 expert 后对 partial output 求和是正确的，并在 4×A100 上显著改善了 skew 下的延迟，但它切的是所有 expert。CRAFT 指出完整复制 expert 浪费显存，甚至会降低 goodput。UltraEP 指出在 4/8 GPU 节点上跨节点搬权重代价过高。
- 想法 **[推断]**：对 EPLB 统计出的 top-k hot expert，把 intermediate 维（768）切成 s 份，放在**同一节点**的 s 个 GPU 上（每份只占 1/s 的显存）。各 rank 算 `down(act(gate_up_slice))` 得到 partial sum。因为 dispatch 已经是 allgather、combine 已经是 reduce-scatter（求和），**不需要任何新的通信**。kernel 层面需要把 `expert_map` 扩展成 (expert, n_offset, n_len)，`fused_moe` 的两个 GEMM 支持 per-expert 的 N 切片。还可以按每个 step 实际的 token 数动态决定 hot expert 是否走切分路径（借用 LLEP 的 λ 阈值思路）。
- 风险：切分后单个 tile 的 N 变小，SM 利用率可能下降；需要测 768/s 的 tile 效率。

**G2. 为 SM80 的 Triton `fused_moe` 加入感知不均衡的 persistent tile 调度**
- 依据 [论文报告/源码]：vLLM `fused_moe` 不是 persistent kernel，grid 取上界，config 只按总 M 查表，SPLIT_K=1。Static Batching 在 H800 上 worst-case 分布只有 59% peak，best case 91%，并且 busy/non-busy 交错有效。PyTorch blog 中 persistent + grouped ordering 带来 1.33–1.5×（H100，包含 TMA 的贡献）。MonoMoE 的 weight-major 做法在 decode 上比 vLLM Triton 快 1.54×（H200）。
- 想法 **[推断]**：在 SM80 上，(a) 在 GPU 上根据 `topk_ids` 直接生成只覆盖本地非空 expert 的 TilePrefix，避免对 -1 block 发 launch 和写零；(b) 每个 expert 选不同的 BLOCK_M（例如冷 expert 用 16、热 expert 用 64/128），decode 时冷 expert 改用 "token 放 N 维" 的 swap-AB 形式；(c) persistent grid 加 atomic work queue，按 Static Batching 的方式交错大小 tile，减小 tail。这些都不需要 TMA/wgmma。
- 先测量：在本项目的真实 routing trace 上，比较 per-rank `fused_moe` 时间与"同样 token 总数但均匀分布"时的差距，判断 G 层还有多少空间（可能不大，见 §2-C-0 的推断）。

**G3. 用 device-initiated 的 AG/RS 与 grouped GEMM 融合，去掉 barrier 对 straggler 的放大**
- 依据 [论文报告]：ZeRO-Prefill 和 AMoE 都认为每层同步的 barrier 把 routing skew 放大成 straggler。Flux 可以在 SM80 上 build AG+grouped GEMM 和 grouped GEMM+RS。FlashMoE 支持 SM70+，并在 Slingshot-11 上通过 NVSHMEM libfabric 跑过多节点。NCCL 2.28+ 的 device API 中，LSA（节点内 load/store P2P）要求设备之间能 CUDA P2P；GIN 的文档只列出 NVIDIA CX4+ NIC，**Slingshot（HPE Cassini）上能否用 GIN 文档没有说明**（[NCCL device API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html)）。
- 想法 **[推断]**：节点内用 NCCL LSA 或 NVSHMEM 做 tile 粒度的 push-RS：轻载 rank 一算完 tile 就推送 partial result，重载 rank 的尾部与其他 rank 的 combine 重叠；节点间仍走 host NCCL（OFI）。与 G1 组合时，hot expert 的切片也可以按 tile 推送。用 Triton-distributed 写原型最快（同属 Triton 技术栈）。
- 风险：FlashMoE 与 Comet 都没有在 skew 场景下给出与 dropless serving 语义一致的系统性评测，这本身就是一个可做的评测点。

**G4. 用 tile 数或权重字节数作为平衡目标，配一个能放进 decode step 的 GPU 端 solver**
- 依据 [论文报告]：LPLB 自述只平衡 token 数，不考虑 GEMM 的非线性代价，节点内 solver 约 100µs。UltraEP 的 solver 0.111 ms，并认为 decode 是 memory-bound。EPLB、CRAFT 都以 token 数作为负载度量。
- 想法 **[推断]**：A100 上 decode 时，每个 rank 的 MoE 时间近似为 "被激活的本地 expert 数 × 9.4MB / HBM 带宽" 加上 padding 后的 tile 数，与 token 总数不是线性关系。可以 (a) 离线 profile 出 `t(n_tokens)` 的分段代价模型，替代 EPLB/CRAFT 的 token-count 目标；(b) 每层每步的决策（例如 G1 中 hot expert 走切分路径还是本地路径）用 O(E) 的贪心放在 router kernel 的 epilogue 里完成（目标 <10µs），而不是用 LP。
- 需要先验证：Qwen3-30B 在 4–16 卡、DP-attention 下，decode 每个 rank 的 per-expert token 数分布，以及 `fused_moe` 时间与"激活 expert 数"的相关性。

**G5.（测量本身就是空白）在 A100 + DP-attention + allgather EP 上量化 Qwen3-30B 的不均衡损失**
- 依据 [论文报告]：已有测量要么只给 token skew（ZeRO-Prefill：16.15×，没有吞吐损失），要么是 A800 EP8 的 under-utilization（EasyBalance：0.37），要么来自 Hopper + DeepEP（LMSYS），或是 DeepSeek/Kimi 规模的模型（CRAFT）。
- 想法 **[推断]**：没有找到同时满足 "A100 + vLLM/SGLang + Qwen3-30B-A3B + EP4–16 + allgather/RS" 的公开测量。建议做三组对比：真实 routing、force-balanced routing（UltraEP 用作理想上界的做法）、EPLB。把每层时间拆成 max-rank compute − mean-rank compute、collective 等待、kernel 内 padding 三部分。这样可以直接看出 G1–G4 各自的上限，也可以作为论文的 motivation 一节。

---

## 4. 相关工作的 baseline 用的是什么（2026-10-29 核对）

逐篇读了实验部分（arXiv HTML 全文、README 或 blog）。"未说明"表示原文没写。

### 按 baseline 类型分
| baseline 类型 | 工作（baseline 原文） |
|---|---|
| 训练/研究框架里的标准 EP（all-to-all） | MegaBlocks（Megatron-LM 里的 Tutel）；Lina（DeepSpeed）；ExFlow（DeepSpeed）；MoETuner（Megatron-LM）；Capacity-Aware（Megatron-LM，DP8+EP8）；HarMoEny（DeepSpeed-Tutel、FastMoE、FasterMoE、ExFlow）；Comet（Megatron-CUTLASS/TE、FasterMoE、Tutel）；FlashDMoE（Comet、FasterMoE、Megatron v0.11）；MoEShard（DeepSpeed-MoE）；Director（DeepSpeed 默认放置，Colossal-AI）；GRACE-MoE（Tutel、MegaBlocks、vLLM 等） |
| 自己写的 PyTorch "标准 EP" | LLEP（torch NCCL all-to-all）；EasyBalance（自研原型，torch all_to_all_single） |
| kernel 库 / 单卡 | ScatterMoE（MegaBlocks、HF）；TritonMoE 2605.23911（MegaBlocks、cuBLAS 循环，A100）；SonicMoE（ScatterMoE、DeepGEMM）；PyTorch persistent grouped GEMM blog（PyTorch for 循环）；PyTorch locality-aware blog（vLLM Triton fused_moe，A100）；TileLink（cuBLAS/CUTLASS+NCCL、vLLM fused GroupGEMM）；Static Batching（无对比，只报峰值百分比） |
| vLLM | MonoMoE（vLLM Triton fused_moe，集成进 vLLM，H200，端到端用 TP 不是 EP）；EPS-MoE（vLLM TP，集成进 vLLM，H800）；ZeRO-Prefill（vLLM v0.11.0 的 DP+EP 等五种并行，A100/H100/H200，只做 prefill）；MegaFlux（vLLM 0.27.1，B200）；MegaScale-Infer（vLLM、TensorRT-LLM） |
| SGLang | CRAFT（SGLang v0.4.8 + EPLB，A100-80GB，NCCL P2P）；Sem-MoE（SGLang 插件，Qwen3-30B-A3B，DeepEP，GPU 未说明）；UltraEP（SGLang v0.5.9 + DeepEP，只做 prefill）；Libra（SGLang v0.4.10，AllGather dispatch，H200，只做 prefill）；PROBE（SGLang 静态 EP + EPLB，DeepEP，Hopper）；ExpertPlex（SGLang，H800）；AMoE（改过的 SGLang，A100）；LMSYS 96×H100、Waterfill/LPLB blog（SGLang + DeepEP） |
| 同时比 vLLM 和 SGLang | 没找到 |

### baseline 是默认参数还是调过参（2026-10-29 核对）
逐篇读了实验设置。**没有一篇说自己扫过 baseline 的服务参数**（batch、max running requests、chunked prefill、CUDA graph、
fused_moe kernel 配置）。大多数是"默认"或"没写"。
- **明确调过 baseline**：SmartMoE（手调 FasterMoE）；MonoMoE（vLLM 按形状 tuned 的 fused_moe 配置，同走 CUDA graph）；
  EPS-MoE（声称 kernel 调到最佳，无细节）；MegaBlocks（扫 Tutel capacity factor、各系统用最大 micro-batch）；
  ExpertPlex（只调 chunk size）；UltraEP（优化 EPLB 接入、调 DeepEP）；ZeRO-Prefill（扫并行策略取最好，其余默认）。
- **设置对齐但没调**：MegaFlux（同精度、同 replica 预算）、Lina（通信特性一致）、TileLink（并行配置一致）、
  HarMoEny / MoEShard（为免丢 token 调大 capacity factor）、CRAFT / PROBE（共享 chunked prefill 和 batch，写明 EPLB 预算）。
- **baseline 就是方法关掉**：Capacity-Aware、EasyBalance、LPLB（Waterfill blog）、LLEP（自研朴素 EP）。
- **默认或没写**：ExFlow、MoETuner、Sem-MoE、GRACE-MoE、Director、ScatterMoE、TritonMoE、SonicMoE、两篇 PyTorch blog、
  MegaScale-Infer、Comet（baseline 未调，Comet 自身按配置 profile）。
- **baseline 被削弱或不对等**：AMoE（改 SGLang，选 MQA 突出优势）、FlashDMoE（FP32 对 FP16）、
  Triton-distributed（DeepEP 用 IBRC、FLUX 数字照抄）、TritonMoE（MegaBlocks 没开 grouped-GEMM 扩展）、
  ScatterMoE（MegaBlocks 用更小 batch）；方法自身做了搜索而 baseline 没有：ExpertPlex、MegaScale-Infer、Comet、CRAFT（R 扫过）。
- **对本项目**：用框架默认参数做 baseline 和领域常规一致；kernel 级对比里，只有 MonoMoE 明确用了 tuned 的 vLLM fused_moe 配置，
  这是 kernel 对比中最强的 baseline 处理方式。

### 我们的负载和相关工作比（2026-10-29 核对）
我们：ShareGPT 截成固定输入 1024 / 输出 512（ignore_eos），请求一次全发（rate=inf），每卡 200–500 条；
不均衡 = 真实路由 + 合成（balanced、Zipf α 0.5/1.0/1.5）；kernel 测试回放服务中记录的每层路由，token 数 416–32768；准确率用 GSM8K。
- **数据集**：用 ShareGPT 的只有 Sem-MoE（作 prompt）和 ExpertPlex（采样长度）。主流是语料（Pile、WikiText、enwik8、bookcorpus）、
  任务集（MMLU、GSM8K、数学、代码、LongBench），MegaScale-Infer 用生产数据。我们只有 ShareGPT 一种，**偏单一**。
- **长度**：很多论文只测 prefill（输出 1 个 token：Waterfill blog、ZeRO-Prefill；只测 prefill：UltraEP、Libra、MegaFlux 端到端）
  或只给固定形状；明确固定输出长度的只有 CRAFT（4096/256）、MonoMoE（1600/200）、Sem-MoE（未给值），没有一篇写 ignore_eos。
  我们 1024/512 写得更清楚，decode 比例更高。
- **发送方式**：rate=inf / 离线 batch 是主流（Waterfill blog、ZeRO-Prefill、EasyBalance、Libra、各 kernel 论文）；serving 论文用 Poisson
  （CRAFT、UltraEP、Sem-MoE、ExpertPlex、AMoE）。我们和前者一致，**没有测按速率到达时的延迟**。
- **不均衡来源**：几乎都用真实路由。合成的有 Zipf（MegaFlux κ≈3/6、TritonMoE α=1.2/2.0）、power-law（UltraEP，无参数）、
  热点比例（HarMoEny、LLEP、MoEShard）、std（Comet）、指数拟合（AMoE）、手工极端（Static Batching）、重复 prompt（PROBE）。
  我们实测 κ = E·Σp²（整次运行、每层平均）：natural 1.56（各层 1.26–2.12），zipf 0.5/1.0/1.5 为 1.45/3.98/7.05，
  最热 expert / 均值 3.7、5.3、13.4、15.9。zipf_1.0、zipf_1.5 正好覆盖 MegaFlux 的 κ≈3、6。
- **kernel token 规模**：我们 416–32768，在相关工作范围内（TritonMoE 32–2048、MonoMoE 1–8、Static Batching 4096、Comet 8K/16K、
  FlashDMoE ≤16K、SonicMoE 16K–131K）。在 kernel 级回放服务中记录的每层路由的，只有我们和 MegaFlux（κ 分档的真实 trace）。
- **准确率**：多数没测。测了的：Capacity-Aware（LM-Harness，含 GSM8K 5-shot）、MonoMoE（GSM8K 5-shot、HumanEval）、
  训练类（ScatterMoE、SonicMoE、MegaBlocks 用 ppl/任务）。我们 GSM8K 200 题属于同一水平；用标准 5-shot、全量题更稳。
- **结论**：总体同一水平，在长度说明、合成倾斜覆盖面、准确率检查上比多数论文更完整；两处偏弱：只有 ShareGPT 一个数据集；
  只测满载吞吐，没有按速率到达的延迟/SLO。

### 和本项目最接近的
- **Qwen3-30B-A3B**：Sem-MoE（SGLang）、EasyBalance（A800，自研）、GRACE-MoE（A100，基于 MegaBlocks）、MegaFlux（真实 trace，B200）、Director、ZeRO-Prefill（在 A100+vLLM 上测了它的 skew，作为动机）。
- **A100 + serving 引擎 + 不均衡**：CRAFT（SGLang，A100-80GB，但做的是 replica 放置）；AMoE（改过的 SGLang）。没有找到在 A100 上、在 vLLM/SGLang 里、针对不均衡做 kernel 级优化的工作。
- **kernel 级 + 不均衡**：TritonMoE（A100 单卡，Zipf skew，对比 MegaBlocks）；MegaFlux（B200，vLLM 内，真实 skew trace）；Static Batching（H800/H20 单卡）；Comet（std sweep，Megatron）。
- **dispatch 方式**：大多数用 all-to-all（近期多为 DeepEP，需要 Hopper）。用 all-gather 的只有 Libra（SGLang）和本项目（vLLM 在 A100 上的默认 allgather/reduce-scatter）。

### 链接
MonoMoE https://arxiv.org/html/2609.04244 ；Sem-MoE https://arxiv.org/html/2503.04398 ；CRAFT https://arxiv.org/html/2603.28768 ；
ZeRO-Prefill https://arxiv.org/html/2605.02960 ；MegaFlux https://arxiv.org/abs/2610.00671 ；TritonMoE https://arxiv.org/html/2605.23911 ；
GRACE-MoE https://arxiv.org/html/2509.25041v4 ；Libra https://github.com/SNU-ARC/Libra ；PROBE https://arxiv.org/html/2602.00509v2 ；
ExpertPlex https://arxiv.org/abs/2607.18002 ；EPS-MoE https://arxiv.org/html/2410.12247v2 ；AMoE https://arxiv.org/html/2505.08944v2 ；
UltraEP https://arxiv.org/html/2606.04101 ；Comet https://arxiv.org/html/2502.19811 ；FlashDMoE https://arxiv.org/html/2506.04667 ；
MoEShard https://arxiv.org/html/2503.08467 ；LLEP https://arxiv.org/html/2601.17111 ；EasyBalance https://arxiv.org/html/2608.07964 ；
SonicMoE https://arxiv.org/abs/2512.14080 ；Director https://arxiv.org/abs/2607.08782 ；PyTorch locality-aware blog https://pytorch.org/blog/accelerating-moe-model/

### 按发表 venue 看（2026-10-29 补充）
"arXiv" 表示只查到预印本，没查到正式发表。
- **单卡 / kernel 对比**：MegaBlocks（MLSys'23）、TileLink（MLSys'25）、ScatterMoE（arXiv'24）、Static Batching（arXiv'25）、
  SonicMoE（arXiv'25）、Triton-distributed（arXiv'25）、TritonMoE（arXiv'26）、PyTorch 两篇 blog。
- **推理引擎**：MegaScale-Infer（SIGCOMM'25，vLLM、TensorRT-LLM）、CRAFT（MLSys'26，SGLang）、Sem-MoE（ICLR'26，SGLang）、
  Libra（ICLR'26，SGLang）、MonoMoE / ZeRO-Prefill / MegaFlux / GRACE-MoE（arXiv'26，vLLM）、EPS-MoE（arXiv'24，vLLM）、
  UltraEP / PROBE / ExpertPlex（arXiv'26，SGLang）、AMoE（arXiv'25，SGLang）、LMSYS blog。
- **训练框架 / 自研标准 EP**：Lina（ATC'23）、ExFlow（IPDPS'24）、Comet（MLSys'25）、FlashDMoE（NeurIPS'25）、
  MoEShard（EuroMLSys'25 workshop）、Capacity-Aware（ICLR'26）、LLEP（ICML'26）、EasyBalance（ICML'26）、Director（INFOCOM'26）、
  MoETuner（arXiv'25）、HarMoEny（arXiv'25）。
来源：MegaScale-Infer SIGCOMM'25 https://chaojin0310.github.io/files/papers/SIGCOMM25-MegaScale-Infer.pdf ；
ExFlow IPDPS'24 https://par.nsf.gov/servlets/purl/10568449 ；ScatterMoE、EPS-MoE 只查到 arXiv。
