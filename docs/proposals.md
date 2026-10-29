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
需要把不均衡和通信、算子效率放在一起处理。主线是重写 MoE 的核心 kernel（P4），
让负载倾斜时最慢的 rank 也能高效地算完。

## 方案（按 证据强度 / 实现代价 排序）
按用户要求只做 kernel 改写、不动 token 调度：P2（hot expert 按中间维切到多卡，即 survey §3 G1）已删除；
P3 属于通信，暂不做。和已有工作的关系见 `docs/optimizations.md`。


### P1. EP 下 MoE glue 只处理本地行（便宜、确定有收益）——已实现，见 `docs/optimizations.md`
把 SiLU-and-mul 融合进第一个 GEMM 的 epilogue，或者让 activation kernel 按 `sorted_token_ids`
只处理本地行。预期：prefill step 在 4 卡约 −7%，8 卡约 −12%，16 卡约 −15%
（glue 61 / 112 / 205 ms 中大部分可省）。
这不专门针对不均衡，但能作为后续工作的更强 baseline。

### P3. 通信：用去重的 all-to-all 替换 all-gather / reduce-scatter，并与 expert GEMM 重叠（规模化后收益最大）
EP16、top-8 时，一个 token 平均只会用到 16 个 rank 中的约 6 个，all-to-all 可以少传约 60% 的数据。
节点内走 NVLink，节点间走 Slingshot，分层 dispatch。不均衡会让热点 rank 收到更多 token，
参考 Flux（SM80 上的 AG+GEMM / GEMM+RS）、FlashMoE（SM70+，Slingshot）。

### P4. 面向大 M 的 fused_moe：persistent kernel + 感知 skew 的 tile 调度——第一版已实现（persistent、只遍历本卡非空 tile，即 survey §3 G2(a)），见 `docs/optimizations.md`
balanced 时只有 36% 峰值；skew 时热点 expert 的 tile 拖尾。可以用 persistent grid，
按 tile 数做 LPT 排序，并让大小 tile 交错（参考 Static Batching）。prefill 在 balanced 和 skew 下都会受益。

## 建议先补的测量
（与相关工作的负载对比见 `docs/survey.md` 第 4 节"我们的负载和相关工作比"）
- 按速率到达（Poisson）测延迟（TTFT/TPOT）：目前只测满载吞吐（rate=inf），serving 类论文
  （CRAFT、UltraEP、Sem-MoE、ExpertPlex）都报 Poisson 到达下的延迟。
- 换一个领域更集中的数据集（例如代码、数学）重新测 natural 路由：先在 4 卡上只记录路由、算 κ（约 0.25 node-hours，
  等解除暂停后跑；ShareGPT 上真实路由 κ=1.56，prefill 1.55、decode 1.60，各层 1.26–2.12）。ShareGPT 是通用对话，
  Qwen3 训练时又用了 global-batch load balancing，真实 skew 可能被低估。
- 把 kernel microbench 换成 modular 路径之后（已实现，`--path modular`），在 EP8/16 上重测 glue 和 GEMM 的占比。
