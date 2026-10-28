# 下一步方案（基于 baseline 数据，草稿）

## baseline 说明了什么
1. **用真实路由（ShareGPT）时，不均衡对吞吐的影响很小**：4 / 8 / 12 / 16 卡的 headroom 分别是
   1.013 / 0.998 / 1.013 / 1.012。人为注入 skew（zipf_1.0～1.5）在各卡数下损失 5–12%，
   16 卡、zipf_1.5 最大（12%）。
   - decode 占 97% 的 step，而且受内存带宽限制：每个 rank 每步要把几乎所有本地 expert 的权重
     读一遍，token 多少影响不大。
   - prefill 是 compute-bound，会受不均衡影响（4 卡 zipf_1.0：prefill step +13%），
     代价表现为每层 reduce-scatter 上的等待。
2. **跨节点后，all-gather / reduce-scatter 占每个 step 的约 50%（8 卡）到 60–66%（16 卡）**
   （4 卡时 11–17%），比不均衡的影响大得多。每卡吞吐从 4 卡到 16 卡降到 46%。
3. **算子本身效率不高**：Triton fused_moe 在 balanced、大 M 时只有约 36% 的 BF16 峰值；
   EP 下 `silu_and_mul` 对全部 gathered M × topk 行计算（EP4 浪费 3/4，EP16 浪费 15/16），
   prefill 的 MoE glue 从 4 卡的 61 ms 涨到 16 卡的 205 ms，比 expert GEMM 本身（146 ms）还多。

所以，"消除不均衡"本身最多能拿回 headroom（真实路由约 0–1%，强 skew 5–9%）。要明显提高吞吐，
需要把不均衡和通信、算子效率放在一起处理。

## 方案（按 证据强度 / 实现代价 排序）

### P1. EP 下 MoE glue 只处理本地行（便宜、确定有收益）
把 SiLU-and-mul 融合进第一个 GEMM 的 epilogue，或者让 activation kernel 按 `sorted_token_ids`
只处理本地行。预期：prefill step 在 4 卡约 −7%，8 卡约 −12%，16 卡约 −15%
（glue 61 / 112 / 205 ms 中大部分可省）。
这不专门针对不均衡，但能作为后续工作的更强 baseline。

### P2. hot expert 按 intermediate 维切到多个 rank，用现有 reduce-scatter 求和（针对不均衡）
在 all-gather dispatch 下，每个 rank 本来就有所有 token。对每层每步最热的几个 expert，把它的
768 维中间维切成 s 份，分给 s 个 rank 算 partial output，然后由已有的 reduce-scatter 求和，
**不需要新的通信**。需要的改动：`expert_map` 扩展成 (expert, n_offset, n_len)，
fused_moe 的两个 GEMM 支持 N 切片，每个 rank 多存热点 expert 的权重切片。
目标是 prefill 时每层的 straggler 等待（zipf_1.0：4 卡 +48 ms/step，8 卡 +82 ms，16 卡 +213 ms）。
上限 = headroom，强 skew 时 5–12%，真实路由约 1%。

### P3. 通信：用去重的 all-to-all 替换 all-gather / reduce-scatter，并与 expert GEMM 重叠（规模化后收益最大）
EP16、top-8 时，一个 token 平均只会用到 16 个 rank 中的约 6 个，all-to-all 可以少传约 60% 的数据。
节点内走 NVLink，节点间走 Slingshot，分层 dispatch。不均衡会让热点 rank 收到更多 token，
所以可以和 P2 结合，用切分来平衡接收量。参考 Flux（SM80 上的 AG+GEMM / GEMM+RS）、FlashMoE（SM70+，Slingshot）。

### P4. 面向大 M 的 fused_moe：persistent kernel + 感知 skew 的 tile 调度
balanced 时只有 36% 峰值；skew 时热点 expert 的 tile 拖尾。可以用 persistent grid，
按 tile 数做 LPT 排序，并让大小 tile 交错（参考 Static Batching）。prefill 在 balanced 和 skew 下都会受益。

## 建议先补的测量
- 换一个领域更集中的数据集（例如代码、数学）重新测 natural 路由。ShareGPT 是通用对话，
  Qwen3 训练时又用了 global-batch load balancing，真实 skew 可能被低估。
- 把 kernel microbench 换成 modular 路径之后（已实现，`--path modular`），在 EP8/16 上重测 glue 和 GEMM 的占比。
