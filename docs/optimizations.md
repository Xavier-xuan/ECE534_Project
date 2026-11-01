# 优化方案实现与验证

代码：vLLM 分支 `src/vllm`（`moe-imbalance`，基于 v0.32.0，补丁 `patches/vllm/moe-imbalance.patch`）。
所有开关都是环境变量，同一份安装可以跑 baseline 和优化版本。

约束：部署用官方默认的 DEP，其它参数用框架默认值；token 的路由、分配、跨卡分发/汇总都不动，
只改 kernel 内部怎么算完分给它的工作。

## 4 卡结论（2026-10-30）
- **端到端**（每点 1 次 × 800 条，默认参数）：改写后比 vLLM 快 1.8%（natural）/ 1.5%（zipf_1.5），
  比 SGLang 快 8.8% / 7.8%；TTFT 降 4–7%，TPOT 基本不变。
- **kernel 级**（交替 A/B，最慢卡一层 MoE）：4 卡 prefill 1.05–1.07×，decode 走原 kernel（1.00×）。
- **为什么 4 卡收益小**：时间主要在 decode，而 4 卡 decode 时 MoE 已接近 HBM 带宽上限
  （GEMM1 0.83、GEMM2 0.70）；真实路由下不均衡本身只造成约 1% 的损失；prefill 里的 MoE 只占总时间约一成。
- **剩余空间**：decode GEMM2（约 +0.5–1%）、用 CUTLASS 重写 prefill GEMM（约 +1–3%，投入大），都没做。
- **收益更大的是卡多时**：端到端比 vLLM 8 卡 +5.2%、16 卡 +10.9%，比 SGLang 1.34× / 2.17×（natural，见“端到端”）。

## 8–16 卡（kernel 级，2026-10-30）
默认参数下 MoE kernel 遇到的尺寸：prefill 每卡 2048 token（8 卡汇总 16384、16 卡 32768）；decode 每卡同时
约 150（8 卡）/ 176（16 卡）条请求（KV 容量限制），汇总约 1200 / 2800 token。

全部改写（含 decode 激活融合，≤16 个本地 expert 时启用）vs vLLM，独占 A100-SXM4，交替 A/B，最慢卡一层 MoE
（`slurm/ab_kernel_compare.sbatch`，作业 60567757）：

| 场景 | natural | zipf_1.5 |
|---|---|---|
| 4 卡 decode（416） | 1.00× | 1.00× |
| 4 卡 prefill（8192） | 1.14× | 1.11× |
| 8 卡 decode（1200） | 1.16× | 1.16× |
| 8 卡 prefill（16384） | 1.30× | 1.23× |
| 16 卡 decode（2816） | 1.08× | 1.08× |
| 16 卡 prefill（32768） | 1.56× | 1.32× |

所有尺寸输出与原版逐位相同。16 卡 decode 的提升最小，是下一个要看的点。

12 卡（login24 空闲 A100-PCIE，交替 A/B，`results/kernel_login/scale.log`）：decode（1956 token，
每卡约 163 条请求，按 KV 容量从 8/16 卡推算）natural 1.19×、zipf_1.5 1.17×；prefill（24576）1.44× / 1.28×。

### 三个框架对比（8–16 卡，login24，最慢卡一层 MoE 的 kernel 时间之和，50 次取最快）
SGLang 12 卡按它的默认部署：128 个 expert 加 4 个冗余槽，每卡 11 个；默认不做 expert 重映射，
冗余槽不收 token，最后一张卡只有 7 个真实 expert。数据：`results/kernel_login/scale_{vllm,rewritten,sglang}.csv`。

| 场景 | 路由 | 最慢卡负载/均值 | vLLM | SGLang | 改写后 | 比 vLLM | 比 SGLang |
|---|---|---|---|---|---|---|---|
| 8 卡 decode（1200） | natural | 1.16× | 359 µs | 402 µs | 335 µs | 1.07× | 1.20× |
| | zipf_1.5 | 1.79× | 529 µs | 496 µs | 430 µs | 1.23× | 1.15× |
| 12 卡 decode（1956） | natural | 1.36× | 474 µs | 467 µs | 351 µs | 1.35× | 1.33× |
| | zipf_1.5 | 2.48× | 594 µs | 630 µs | 514 µs | 1.16× | 1.23× |
| 12 卡 prefill（24576） | natural | 1.38× | 3277 µs | 4750 µs | 2058 µs | 1.59× | 2.31× |
| | zipf_1.5 | 2.51× | 3555 µs | 5050 µs | 2674 µs | 1.33× | 1.89× |
| 16 卡 decode（2816） | natural | 1.68× | 319 µs | 428 µs | 233 µs | 1.37× | 1.83× |
| | zipf_1.5 | 3.22× | 439 µs | 573 µs | 348 µs | 1.26× | 1.65× |

kernel 时间之和不含 kernel 之间的启动空隙；decode 在服务里走 CUDA graph，没有这些空隙，所以 decode 更接近这一列。
上面的交替 A/B 是每次调用的墙钟时间，含空隙，所以 16 卡 decode 只有 1.08×。
SGLang 在 prefill 尺寸的 glue（排序等）约 1.1 ms，是它比 vLLM 慢的主要原因。

## kernel 改动
| 开关 | 文件 | 内容 |
|---|---|---|
| `MOE_EP_LOCAL_ACTIVATION=1` | `fused_moe/ep_local_activation.py` | SiLU-and-mul 只算本卡 expert 的行（第二个 GEMM 只读这些行）。SGLang 已有类似行过滤 |
| `MOE_EP_LOCAL_ALIGN=1` | `fused_moe/ep_local_align.py` | token 排序（moe_align_block_size）由单线程块改成多线程块的 Triton 实现 |
| `MOE_EP_PERSISTENT_GEMM=1` | `fused_moe/ep_persistent_moe.py` | expert GEMM 改成 persistent kernel：固定数量的线程块（=SM 数），循环处理真正有活的 tile，而不是按汇总后全部 token 启动线程块；tile 计算与 vLLM 原 kernel 相同 |

三项在 token 数（top-k slot 数）小于 16384 时都退回原 kernel（decode），因为那时原 kernel 一样快或更快。

正确性：三项全开时，整层输出和原版逐位相同（EP 4/12/16，M 从 416 到 32768，balanced/uniform/zipf_1.5；
eager 和 CUDA graph）。

## kernel 级结果（单卡 A100-PCIE-40GB，login 节点，最慢那张卡上一层 MoE）
共享 GPU，计时取 50 次中最快的一次（`bench/moe_kernel_analysis.py`），两轮重复差 <0.5%。
数据：`results/kernel_login/`。

| 场景 | 路由 | 最慢卡负载/均值 | vLLM | SGLang | 改写后 | 比 vLLM | 比 SGLang |
|---|---|---|---|---|---|---|---|
| 16 卡 prefill（32768 token） | balanced | 1.00× | 2490 µs | 4179 µs | 1189 µs | 2.09× | 3.52× |
| | natural | 1.67× | 3197 µs | 4940 µs | 1868 µs | 1.71× | 2.64× |
| | zipf_1.0 | 2.39× | 3845 µs | 5632 µs | 2747 µs | 1.40× | 2.05× |
| | zipf_1.5 | 3.24× | 4906 µs | 6451 µs | 3454 µs | 1.42× | 1.87× |
| 4 卡 prefill（8192 token） | balanced | 1.00× | 1333 µs | 2720 µs | 1242 µs | 1.07× | 2.19× |
| | natural | 1.07× | 1487 µs | 1944 µs | 1453 µs | 1.02× | 1.34× |
| | zipf_1.0 | 1.20× | 1682 µs | 2285 µs | 1477 µs | 1.14× | 1.55× |
| | zipf_1.5 | 1.42× | 1965 µs | 2352 µs | 1704 µs | 1.15× | 1.38× |
| 4 卡 decode（416 token） | 各种 | 1.0–1.44× | 275–295 µs | 365–420 µs | 同 vLLM | 1.00× | 1.28–1.42× |
| 16 卡 decode（1664 token） | 各种 | 1.0–3.23× | 192–284 µs | 255–356 µs | 同 vLLM | 1.00× | 1.18–1.32× |

SGLang 一栏是它自己的 Triton fused_moe（`bench/sglang_kernel_analysis.py`，同样的路由、种子和最慢卡；
非本卡 expert 的 id 先映射为 -1，与它的 standard dispatcher 一致），默认 kernel 配置。
工作集远大于 A100 的 40 MB L2（16 卡本卡权重 75 MB、prefill 激活 128 MB；4 卡 decode 权重 302 MB），
所以重复调用时 L2 命中的影响很小。

decode（4 卡 416 token、16 卡 1664 token）走原 kernel，不变。

16 卡 zipf_1.5 最慢卡的分解（原 → 改写后）：排序 208 → 30 µs，GEMM1 1941 → 1771 µs，
激活 870 → 178 µs，GEMM2 1235 → 1062 µs，求和 264 → 264 µs。

## kernel 级复测（2026-10-29）
**独占 GPU（A100-SXM4-40GB，`slurm/kernel_analysis.sbatch`，`results/kernel_dedicated/`）**：三个版本在同一张卡上
先后测，每点取 10 次中最快。改写后比 vLLM：16 卡 prefill 1.17–1.70×，8 卡 1.40–1.64×，12 卡 1.36–1.93×；
比 SGLang 1.28–2.98×（prefill）。但同样走原代码的 16 卡 decode 尺寸（1664 token）在倾斜路由下也差了
13–16%，说明"先测完一个版本再测另一个"会受 GPU 温度/频率漂移影响，单个格子不可信。

**交替 A/B（`bench/ab_kernel_compare.py`）**：同一进程里原版和改写版每轮交替测，取每轮比值的中位数，
漂移对两边一样。login GPU（当时被别人占满，绝对时间不可信，比值可信）上的结果：

| 场景 | balanced | natural | zipf_1.0 | zipf_1.5 |
|---|---|---|---|---|
| 16 卡 prefill（32768 token） | 1.79× | 1.54× | 1.38× | 1.29× |
| 4 卡 prefill（8192 token） | 1.04× | 1.04× | 1.05× | 1.04× |
| 16 卡 decode（1664 token，走原代码） | 1.00× | 1.00× | 1.00× | 1.00× |

以后的 kernel 级对比都用交替 A/B。

## decode 尺寸的激活融合（`MOE_EP_FUSED_DECODE_ACTIVATION=1`，默认关）
decode 时 GEMM 受内存带宽限制，第二次 `tl.dot` 不额外占时间，所以只在 decode 尺寸（top-k slot < 16384）
把 SiLU-and-mul 放进 gate-up GEMM 的 epilogue。输出逐位相同。交替 A/B（login20，最慢卡一层 MoE）：

| 场景 | balanced | natural | zipf_1.5 |
|---|---|---|---|
| 4 卡 decode（416 token） | 0.95× | 1.01× | 0.96× |
| 16 卡 decode（1664 token） | 1.19× | 1.25× | 1.18× |

4 卡没有收益（GEMM1 已在带宽上限附近，4 卡 decode 时 GEMM1 0.83、GEMM2 0.70 的 HBM 带宽），
16 卡有（每卡 8 个 expert、tile 少，GPU 吃不满）。留给以后 8–16 卡用。

## 试过但放弃的
- **更大的 tile**（128×256 等）：最慢卡的 GEMM 不变（约 2.9 ms），瓶颈不在 tile 大小。
- **persistent 循环加 `flatten`**（让下一个 tile 的读与当前 tile 的写回重叠）：交替 A/B 0.98–0.99×，没用。
- **把 SiLU-and-mul 融进第一个 GEMM**：每步两次 `tl.dot`（gate、up）比不融合慢 100–700 µs，
  超过省下的激活时间；把 gate/up 拼成一次 `tl.dot` 的写法更慢且结果不对。A100 上的 Triton 不划算。

## 和已有工作的关系（编号见 `docs/survey.md` 总表）
- **已有的**：persistent grouped GEMM（#25 PyTorch blog，训练、无 EP；#27 ExpertPlex，SGLang、H800，
  用单边 push/pull 替换 DeepEP all-to-all），每个 expert 选不同 tiling（#23 Static Batching，H800/H20），
  按负载选 kernel（#30 EPS-MoE，vLLM、TP），对 vLLM fused_moe 做 SplitK 和 tile 顺序（#31，单卡 decode），
  A100 上用 Triton 融合 gate+up（#28 TritonMoE，单卡、无 EP；Qwen2-MoE、α=2.0 时反而 0.70×，
  和我们融合激活变慢的结果一致）。所以 persistent 调度本身不是新东西。
- **沾边但不同的**：#26 MonoMoE 把 vLLM 的 all-gather / reduce-scatter 换成自己的 dispatch/combine，
  端到端用 TP，没有分析 all-gather 式 EP 下的浪费；#10 Libra 在 SGLang 里用 AllGather dispatch，
  但做的是系统层的复制和 token 切分，不是 kernel。
- **我们的新点**：all-gather 式 EP（vLLM 在 A100 上的默认 `allgather_reducescatter`、SGLang 的
  `--moe-a2a-backend none`）下，每张卡收到所有卡的 token，只算本地约 1/P。vLLM 0.32 已经在 alignment 时
  丢掉非本卡的 slot，`moe_sum` 也会跳过它们；剩下的浪费是 GEMM 的 grid 按汇总后的 token 数启动、
  `silu_and_mul` 处理全部行、`moe_align` 只用一个线程块。我们按本卡实际的活来启动 grid、处理 glue，
  在 A100 上、在 vLLM 和 SGLang 内，用可控的不均衡程度，同时和两者比较。没找到有人做过这一点
  （survey §4：没有同时和 vLLM、SGLang 比较的工作；用 all-gather dispatch 的只有 Libra 和本项目）。
  新意偏工程。

## baseline 的参数设置
两个 baseline 都用框架默认参数，包括默认的 fused_moe kernel 配置；这符合领域常规（survey §4：38 篇里
没有一篇扫过 baseline 的服务参数，大多用默认值或没写）。审稿时可能被问 vLLM fused_moe 是否用了调过的
配置：kernel 对比里处理得最严的是 #26 MonoMoE，用了 vLLM 针对形状调好的配置，两边都走 CUDA graph。
本项目早先调过的 EP 配置还在 `configs/fused_moe/`（默认不启用）；需要时可以加一组"调过配置的 vLLM"
作为补充对照，由用户决定。

## 上限
token 调度不动，最慢那张卡的计算量就固定了（16 卡 zipf_1.5 时是平均的 3.24 倍）。kernel 只能让它
每单位工作更快：同样大小的稠密 GEMM，cuBLAS 在这张卡上约 0.67 峰值，改写后的 GEMM1 约 0.60、
GEMM2 约 0.50。剩下的空间主要在 GEMM2 和求和（已在内存带宽上限，只能靠融合）。

## 端到端
`slurm/compare_sweep.sbatch`：同一作业里跑 vLLM baseline、vLLM + 改写 kernel（`optimized`）、
SGLang baseline，用 `python bench/compare_summary.py` 汇总。
- 指标：输出吞吐，以及中位 TTFT 和 TPOT（`vllm bench serve` 本来就记录）。request rate=inf 时，
  TTFT 主要是排队时间，反映 prefill 的处理速度；TPOT 反映满 batch 下 decode 一步的耗时。
  kernel 改动主要作用在 prefill（decode 走原 kernel），所以预期 TTFT 下降、TPOT 基本不变。
- 准确率（GSM8K，`slurm/validate_optimizations.sh`）等优化全部做完再测（用户决定）；
  kernel 改动本身已验证输出与原版逐位相同。

### 4 卡（1 节点 interactive，每点 1 次 × 800 条，`results/compare/`）
| 路由 | vLLM | SGLang | 改写后 | 比 vLLM | 比 SGLang | TTFT 中位（vLLM/SGLang/改写后） | TPOT 中位 |
|---|---|---|---|---|---|---|---|
| natural | 6924 tok/s | 6481 | 7051 | 1.018× | 1.088× | 8.6 / 26.8 / 8.0 s | 73.3 / 40.0 / 72.5 ms |
| zipf_1.5 | 6413 | 6040 | 6513 | 1.015× | 1.078× | 9.5 / 28.8 / 9.1 s | 79.9 / 44.1 / 77.1 ms |

natural 一行的 vLLM 和改写后是 2026-10-30 在同一节点重测的（vLLM 两次分别 6926、6924 tok/s）；
其余是 2026-10-29 的一次作业。

- 10-29 那次改写后的 natural 无效（已重测）：新节点上编译缓存是空的，新 kernel 有一部分在正式测量时才 JIT 编译，
  编译时其它 rank 都在等，TTFT 中位从 8.5 s 涨到 271 s（TPOT 正常）。原因有两个，都已修：
  (1) token 数每步变化，Triton 按取值特化会反复重编，已对这些参数加 `do_not_specialize`；
  (2) 排序的 `_scan_kernel` 用了 [1024, experts] 的二维比较，单个 kernel 编译要 ~305 s，
  改成按 expert 循环后 ~3 s（输出不变，405 种情况与 vLLM 原 kernel 逐项一致）。
- 4 卡 prefill 的 kernel 只快 ~5%，所以端到端只有 +1.5%；卡越多收益越大（16 卡 prefill kernel 1.3–1.9×）。
- SGLang 的 TPOT 低很多、TTFT 高很多，是两个框架默认调度不同；总吞吐 vLLM 更高。

### 8、16 卡（regular，natural，每点 1 次 × 200×卡数 条，2026-10-30）
作业 60586400（8 卡，2 节点，10.4 分钟）、60588479（16 卡，4 节点，11.0 分钟），vLLM 和改写后在同一作业里。

SGLang：作业 60650529（8 卡，6.5 分钟）、60650531（16 卡，6.8 分钟），2026-11-01，另一次分配（节点不同），参数和数据相同。

| 卡数 | vLLM | SGLang | 改写后 | 比 vLLM | 比 SGLang | TTFT 中位（vLLM/SGLang/改写后） | TPOT 中位 |
|---|---|---|---|---|---|---|---|
| 4 | 6924 tok/s | 6481 | 7051 | 1.018× | 1.088× | 8.6 / 26.8 / 8.0 s | 73.3 / 40.0 / 72.5 ms |
| 8 | 11978 | 9412 | 12602 | 1.052× | 1.339× | 13.7 / 17.8 / 12.4 s | 95.2 / 84.1 / 91.4 ms |
| 16 | 18105 | 9247 | 20086 | 1.109× | 2.172× | 22.6 / 40.2 / 18.6 s | 125.6 / 168.3 / 115.1 ms |

- 卡越多收益越大，和 kernel 级一致：卡多时汇总后的 token 更多，原 kernel 按全部 token 启动线程块和做 glue 的浪费更大。
- TTFT 和 TPOT 都降：8、16 卡 decode 时本地 expert ≤16，decode 激活融合生效，所以 TPOT 也降（4 卡不启用）。
- SGLang 8→16 卡吞吐不涨，是它的默认参数随卡数变化：chunked_prefill_size 按 DP 数均分（4/8/16 卡每卡
  1024/512/256），mem_fraction_static 随 TP 数下降（0.76/0.70/0.58），KV 更少、prefill 更碎。按约束不调。
- 12 卡端到端不做（用户决定）；zipf 路由端到端只有 4 卡。
- 编译缓存：`slurm/compile_cache.sh` 在作业开始时把上次的缓存解压到各节点 `/tmp`，结束时存回
  `cache/compile_cache.tar`，避免每个新节点都从头编译（vLLM 首次启动约 2.5 分钟）。
