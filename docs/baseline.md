# Baseline：Qwen3-30B-A3B，expert 负载不均衡（vLLM 0.32，A100-40GB）

## 总览（所有卡数都用 `NCCL_GRAPH_REGISTER=0`；每格 3 次 run，CV ≤ 3.5%）
output tok/s 和 headroom = 吞吐(balanced) / 吞吐(该路由)：

| | 4 卡 | 8 卡 | 12 卡 | 16 卡 |
|---|---|---|---|---|
| balanced（tok/s） | 9,158 | 12,381 | 15,092 | 16,970 |
| 每卡 tok/s（相对 4 卡） | 2,290（100%） | 1,548（68%） | 1,258（55%） | 1,061（46%） |
| natural | 1.013 | 0.998 | 1.013 | 1.012 |
| zipf_0.5 | 1.051 | 1.034 | 1.033 | 1.034 |
| zipf_1.0 | 1.076 | 1.085 | 1.051 | 1.071 |
| zipf_1.5 | 1.066 | 1.089 | 1.084 | 1.124 |
| natural 的 rank 级 inflation | 1.12 | 1.26 | 1.47 | 1.50 |

结论：
1. 真实路由（ShareGPT）下，不均衡在 4–16 卡都只造成约 0–1% 的吞吐损失，尽管 rank 级
   inflation 从 1.12 增长到 1.50。
2. 人为注入强 skew（zipf_1.0–1.5，inflation 最高 2.6 倍）时，损失 5–12%。16 卡、zipf_1.5 最大，为 12%。
3. 吞吐受限于跨节点通信：从 1 节点到 4 节点，每卡吞吐降到 46%。
4. 原因：decode 占 97% 的 step 且受内存带宽限制（每个 rank 每步都要读几乎全部本地 expert 的权重，
   跟 token 多少关系不大）；跨节点后每层 all-gather / reduce-scatter 约占 step 的一半。
   所以 MoE 计算在 step 时间里的占比，限制了不均衡能造成的损失。

## 固定配置（控制变量）
- 硬件：Perlmutter `gpu&hbm40g`，每节点 4×A100-SXM4-40GB（两两 NV4），driver 580。
- 框架：**vLLM 0.32.0**（4 卡、natural 路由、同一节点对比：vLLM 8,966 vs SGLang 0.5.22 7,189 output tok/s；
  SGLang 在 40GB 上为了不 OOM 只能留约 145K KV token/rank，batch 放不下 104）。
- 并行：DP-attention × N + EP × N，all-gather / reduce-scatter dispatch（A100 上 vLLM 默认）。
- 每 rank batch：`max-num-seqs=104`，`max-num-batched-tokens=8192`
  （2048 / 8192 / 16384 → 8,039 / 9,007 / 8,848 output tok/s）。
- 负载：ShareGPT 文本截成 1024 token 输入，输出 512（ignore_eos），request-rate=inf，
  prompt 数 = 500 × GPU 数。
- fused_moe 配置：EP-aware tune（`bench/tune_moe_ep.py`，见下）。

## 不均衡注入是否生效（4 卡，256 prompts）
| 路由 | rank 级 MoE inflation（Σmax/Σmean） | IR p99 | 最热 expert / 平均 |
|---|---|---|---|
| balanced | 1.000 | 1.09 | 1.0 |
| natural | 1.124 | 1.34 | 3.7 |
| zipf_1.0 | 1.349 | 1.81 | 13.4 |

记录器校验：每层记录的 token 数 = 256 × 1535，和真实值完全一致（padding 已排除）；
4 个 rank 的记录完全相同（记录的是 all-gather 之后的全局视图）。

## 结果

### 端到端，4 卡（3 次 run，`results/e2e/vllm/ngpu4/`）
| 路由 | output tok/s | CV | TPOT p50 | ITL p50 | rank 级 inflation（decode / prefill） | headroom |
|---|---|---|---|---|---|---|
| balanced | 9,103 | 1.2% | 42.1 ms | 32.5 ms | 1.04 / 1.00 | 1.000 |
| natural | 9,087 | 0.7% | 42.4 ms | 32.6 ms | 1.12 / 1.12 | 1.002 |
| zipf_0.5 | 8,799 | 0.3% | 44.1 ms | | 1.14 / 1.14 | 1.035 |
| zipf_1.0 | 8,642 | 0.1% | 44.6 ms | 34.0 ms | 1.35 / 1.35 | 1.053 |
| zipf_1.5 | 8,421 | 2.0% | 45.0 ms | | | 1.081 |

headroom = 吞吐(balanced) / 吞吐(该路由)。fused_moe 默认配置（未 tune）跑 natural：8,961 tok/s，
tune 之后提升约 1.4%。

**4 卡时不均衡的代价很小**：真实路由（natural）基本没有损失，zipf_1.5 也只损失 8%。原因：
- decode 占绝大多数 step（2,503 / 2,576），而 decode 的 MoE 受内存带宽限制
  （M≈416），每个 rank 每一步都会用到几乎全部 32 个本地 expert（natural 平均 31.1 个），
  所以每个 rank 读的权重量一样，token 多少影响不大。
- prefill 才是 compute-bound，会受不均衡影响，但 prefill step 很少。

### 端到端，8 卡（2 节点，`NCCL_GRAPH_REGISTER=0`）
| 路由 | output tok/s | CV | TPOT p50 | rank 级 inflation | headroom |
|---|---|---|---|---|---|
| balanced | 12,381 | 1.2% | 60.2 ms | 1.03 | 1.000 |
| natural | 12,406 | 0.4% | 61.0 ms | 1.26（p99 1.52） | 0.998 |
| zipf_0.5 | 11,976 | 0.0% | 62.7 ms | | 1.034 |
| zipf_1.0 | 11,413 | 3.5% | 64.4 ms | | 1.085 |
| zipf_1.5 | 11,368 | 0.1% | 65.4 ms | | 1.089 |

8 卡 profile（各 rank 平均，每 step ms）：
| | balanced | natural | zipf_1.0 |
|---|---|---|---|
| prefill step | 716（NCCL 342） | 729（NCCL 353） | 789（NCCL 415） |
| decode step | 41.6（NCCL 19.2） | 42.3（NCCL 19.5） | 44.8（NCCL 20.9） |

**跨节点之后，瓶颈变成每层的 all-gather / reduce-scatter**，大约占每个 step 的一半
（4 卡时 prefill 只占 17%、decode 占 11%）。每 rank 的 expert 计算量：prefill 和 4 卡一样，
decode 因为要读的 expert 权重少了一半，也减半。所以 natural 路由 26% 的 rank 级不均衡在这里
看不出来；zipf 的代价仍然主要表现为 NCCL 等待。MoE glue 从 61 涨到 113 ms/prefill step，
原因是 `silu_and_mul` 的工作量正比于 gathered M × topk（见下面的问题列表）。

### 端到端，12 卡（3 节点；EP12 时 8 个 rank 各 11 个 expert、4 个 rank 各 10 个）
| 路由 | output tok/s | CV | TPOT p50 | rank 级 inflation（decode / prefill） | IR p99 | headroom |
|---|---|---|---|---|---|---|
| balanced | 15,092 | 0.4% | 72.9 ms | 1.06 / 1.03 | 1.10 | 1.000 |
| natural | 14,897 | 0.3% | 74.2 ms | 1.47 / 1.45 | 1.92 | 1.013 |
| zipf_0.5 | 14,615 | 0.8% | 75.0 ms | 1.44 / 1.44 | 1.84 | 1.033 |
| zipf_1.0 | 14,357 | 0.5% | 78.6 ms | 2.19 / 2.19 | 3.32 | 1.051 |
| zipf_1.5 | 13,926 | 0.6% | 81.4 ms | 2.59 / 2.59 | 4.19 | 1.084 |

即使最忙的 rank 每层拿到平均 2.6 倍的 token，端到端也只损失 8%。在这个配置下，不均衡的代价
被 MoE 计算在 step 时间里的占比限制住了（跨节点通信占了大头）。另外 natural 和 zipf_0.5 的平均
inflation 差不多（1.47 vs 1.44），损失却差了 2 个百分点：只看平均 inflation 不足以预测代价，
还要看 skew 在各层、各 step 之间怎么分布。

### 端到端，16 卡（4 节点）
| 路由 | output tok/s | CV | TPOT p50 | rank 级 inflation | IR p99 | headroom |
|---|---|---|---|---|---|---|
| balanced | 16,970 | 1.1% | 86.5 ms | 1.03 / 1.00 | 1.06 | 1.000 |
| natural | 16,763 | 1.4% | 88.9 ms | 1.50 / 1.52 | 1.92 | 1.012 |
| zipf_0.5 | 16,410 | 1.8% | 91.1 ms | 1.58 | 2.22 | 1.034 |
| zipf_1.0 | 15,839 | 1.0% | 94.8 ms | 2.57 | 4.28 | 1.071 |
| zipf_1.5 | 15,102 | 2.4% | 99.8 ms | 3.14 | 5.51 | 1.124 |

（8 卡的 zipf inflation：zipf_0.5 1.29，zipf_1.0 1.77，zipf_1.5 2.05）

### Profile：不均衡在各卡数下的代价（各 rank 平均，每 prefill step ms，括号里是 NCCL）
| | balanced | natural | zipf_1.0 |
|---|---|---|---|
| 4 卡 | 382（65） | 375（75） | 429（103） |
| 8 卡 | 707（338） | 729（353） | 789（415） |
| 16 卡 | 1,160（690） | 1,236（746） | 1,373（881） |

多出来的时间几乎都在 NCCL 里，也就是每层 reduce-scatter 上等最慢的 rank。decode 的 profile
窗口（80 个 step）里各 run 的组成不同，噪声较大，以端到端数据为准。

### Profile：balanced 在不同卡数下的对比（各 rank 平均，每 step ms，`results/profile/ngpu*/balanced/breakdown.json`）
| | 4 卡 | 8 卡 | 16 卡 |
|---|---|---|---|
| prefill step | 382 | 707 | 1,160 |
| 　NCCL（占比） | 65（17%） | 338（48%） | 690（60%） |
| 　fused_moe | 134 | 137 | 146 |
| 　MoE glue | 61 | 112 | 205 |
| decode step | 29.7 | 43.9 | 64.7 |
| 　NCCL（占比） | 3.2（11%） | 20.8（47%） | 43.0（66%） |
| 　fused_moe | 11.8 | 7.5 | 5.2 |
| 　MoE glue | 1.3 | 2.2 | 3.9 |

- 每个 rank 真正的 expert 计算（fused_moe）在 prefill 基本不变；decode 时随本地 expert 数减少而下降。
- all-gather / reduce-scatter 的数据量正比于 gathered token 数（随卡数线性增长），16 卡时占 step 的 60–66%。
- 16 卡时 prefill 的 MoE glue（205 ms）已经超过 expert GEMM 本身（146 ms），原因见下面问题列表里的 `silu_and_mul`。

### 预估：同样的路由放到更大的 EP（把 4 卡记录到的 per-expert 计数按 linear placement 重新分组）
rank 级 MoE inflation（decode / prefill）：

| 路由 | EP4 | EP8 | EP12 | EP16 |
|---|---|---|---|---|
| natural | 1.12 / 1.12 | 1.26 / 1.27 | 1.47 / 1.46 | 1.51 / 1.54 |
| zipf_0.5 | 1.14 | 1.29 | 1.45 | 1.58 |
| zipf_1.0 | 1.35 | 1.78 | 2.19 | 2.58 |
| zipf_1.5 | 1.48 | 2.05 | 2.59 | 3.15 |

decode 时每个 rank 激活的 expert 比例在各个 EP 下都接近 100%。但 decode 的 gathered M 会随卡数增大
（4×104 = 416 → 16×104 = 1664），每个本地 expert 每步分到 52–104 个 token，开始往 compute-bound 走。
所以预计 12–16 卡时不均衡的代价会明显变大（以实测为准）。

### Profile，4 卡（`results/profile/ngpu4/`，每 step 的 GPU 时间，ms）
| | balanced | natural | zipf_1.0 |
|---|---|---|---|
| prefill step | 382 | ~375 | 430（+13%） |
| 　fused_moe（各 rank） | 131–137 | 119–143 | 131–146 |
| 　NCCL（各 rank） | 60–68 | 64–79 | 90–109 |
| decode step | 29.7 | 29.5 | 31.7（+7%） |

balanced 时间分布：
- prefill：MoE 约 51%（fused_moe 35% + glue 16%），NCCL 17%，dense GEMM 14%，attention 13%；
- decode：MoE 约 44%，attention 29%，NCCL 11%，dense 9%（GPU busy 约为 ITL 的 91%）。

**不均衡的代价主要表现为 NCCL 等待，而且是每一层都有**。zipf 每层的热点 expert 在不同 rank 上，
所以每个 rank 都会在一部分层里当 straggler、在另一部分层里等别人。按 rank 汇总的 fused_moe
看起来比较平均（max/mean 1.07），但每层的等待会累加起来（zipf_1.0 的 prefill step 多了 48 ms）。

### Kernel 级（单卡，EP4 的一个 MoE 层，tuned 配置，`results/kernel_bench/ep4.csv`）
M = all-gather 之后的 token 数（decode 约为 4×104 = 416，prefill 约为 4×8192 = 32768）。
表中是最慢 rank 的耗时，以及它相对 balanced 的倍数：

| M | balanced | zipf_0.5 | zipf_1.0 | zipf_1.5 | balanced 的效率 |
|---|---|---|---|---|---|
| 64 | 260 µs | 1.01 | 0.92 | 0.62 | HBM 75% |
| 512 | 314 µs | 1.00 | 1.08 | 1.06 | HBM 62% |
| 2048 | 480 µs | 1.10 | 1.25 | 1.37 | 26% 峰值 FLOPs |
| 8192 | 1.41 ms | 1.14 | 1.30 | 1.38 | 35% 峰值 |
| 16384 | 2.77 ms | 1.10 | 1.25 | 1.34 | 36% 峰值 |

- **decode（M 小）**：受内存带宽限制，耗时取决于要读多少个本地 expert 的权重，跟 token 数关系不大。
  skew 很重时激活的 expert 反而变少，所以更快（0.62×）。
- **prefill（M 大）**：最慢 rank 的耗时随它的 token 数增长，但增长比 token 数慢
  （zipf_1.0 时它有平均 1.43 倍的 token，耗时只有平均的 1.21 倍）。原因是 token 多的
  expert，GEMM 的 arithmetic intensity 更高。
- **balanced 时 Triton fused_moe 也只有约 36% 的 BF16 峰值**：这是独立于不均衡的另一块优化空间。

## 已发现的问题 / 线索
- vLLM 自带的 `benchmark_moe.py --enable-expert-parallel` 让全部 M 个 token 都路由到本地
  expert；但 DP+EP 实际运行时，rank 拿到的是 all-gather 后的 M 个 token，其中只有约 1/EP 的
  (token, slot) 是本地的，而运行时又按这个 M 查配置。所以官方工具 tune 出来的是一个本地负载
  高 EP 倍的场景。我们的 tuner 直接测真实调用。
- A100-40GB + EP 在 vLLM 里没有现成的 fused_moe 配置（默认配置有 warning）。
- EP 下 MoE glue 有浪费（`experts/triton_moe.py`）：vLLM 0.32 在 alignment 阶段已经丢掉
  远端 slot，`moe_sum` 也会跳过它们，但 `silu_and_mul` 仍然对全部 `num_tokens × topk`
  行计算，EP4 时其中约 3/4 是未写入的行（EP16 时是 15/16）。prefill（M=32768）每层大约
  浪费 0.9 GB 显存读写，估计占 prefill step 的约 7%。
- 我的 kernel microbench 调用的是 free function `fused_experts`（会把整块输出清零，并对全部行
  做 activation 和 sum），绝对时间比 serving 时走的 modular `TritonExperts` 高；
  做优化之前要把 microbench 改成调用 modular 路径。
- 多节点：NCCL 走 AWS OFI plugin（cxi，4 个 NIC）。CUDA graph capture 时 NCCL 的
  network buffer registration 会失败，需要设置 `NCCL_GRAPH_REGISTER=0`。4 卡在这个设置下重跑了一遍
  （`results/e2e_graphreg0/`）：balanced 9,158 vs 9,103，差异在噪声范围内。总览表里 4 卡用的是这次重跑的数据。
- SGLang 的 JIT/allreduce cache 默认写在 `$HOME`，Perlmutter 计算节点上不支持 flock（errno 524），
  所有 cache 都要放到节点本地的 `/tmp`（见 `env.sh`）。
