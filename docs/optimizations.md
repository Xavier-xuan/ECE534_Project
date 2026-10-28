# 优化方案实现与验证（P1、P2）

代码：vLLM 分支 `src/vllm`（`moe-imbalance`，基于 v0.32.0，补丁在 `patches/vllm/`），
加上本项目的 `moe_optimization/`。所有开关都是环境变量，同一份安装可以跑 baseline 和优化版本。

## 对比方式
`slurm/compare_sweep.sbatch`：同一个 GPU 数的作业里依次跑以下 variant，每个 variant
跑 5 种路由、每种 3 次，部署配置与 baseline 完全相同（`slurm/serve_*.sh`、`batch_config.sh`）。
结果在 `results/compare/<variant>/<framework>/ngpu<N>/<strategy>/`，汇总用
`python bench/compare_summary.py`（每个 variant 相对 vLLM 和 SGLang baseline 的比值）。

| variant | 内容 |
|---|---|
| `vllm` | vLLM baseline（与优化版本同一作业、同一组节点） |
| `sglang` | SGLang baseline（单独作业） |
| `local_glue` | vLLM + P1 |
| `hot_split` | vLLM + P1 + P2 |
| `eplb` | vLLM 自带 EPLB（约每 rank 1 个冗余 expert，每 500 步按最近 500 步重排），作为 SOTA 对照 |

SGLang 的配置：同样的 DP-attention + EP、同样的每 rank batch 上限、同样的 tuned Triton 配置
（`configs/sglang_moe`，符号链接到 vLLM 的 tuned 文件）。差异：SGLang 要求 128 能被 EP 整除，
12 卡时加 4 个冗余 expert 槽位（每 rank 11 个），vLLM 是 11/10 不均匀放置。
SGLang 的路由注入在 `routing_control/sglang_plugin.py`，与 vLLM 用同一套分布和每层置换。

## P1：EP 下 MoE glue 只处理本地行
baseline profile（16 卡 prefill，每 step）：`act_and_mul` 158 ms、`moe_sum` 28 ms、
`moe_align_block_size` 27 ms，fused_moe GEMM 本身约 146 ms。

- **`MOE_EP_LOCAL_ACTIVATION=1`**（`fused_moe/ep_local_activation.py`）：SiLU-and-mul 只遍历
  `sorted_token_ids` 里的行（第二个 GEMM 只读这些行）。persistent grid，行数在 device 上读，
  CUDA graph 安全。与 vLLM 的 `act_and_mul` 逐位相同（同样的 fp32/bf16 舍入）。
  SGLang 已有类似的行过滤（`silu_and_mul(..., expert_ids=topk_ids)`），但仍对所有行发起线程。
- **`MOE_EP_LOCAL_ALIGN=1`**（`fused_moe/ep_local_align.py`）：vLLM 的 CUDA
  `moe_align_block_size` 计数只用一个 thread block，gathered M×top_k ≈ 1M 时每层约 0.5 ms。
  改成 Triton 三段：多 block 直方图（每 block 每 expert 一次 atomic）→ 扫描 → 多 block scatter
  （每 block 每 expert 预留一段）。输出与原 kernel 契约一致（expert 内 token 顺序可能不同，不影响任何 GEMM 行）。
  小于 16384 个 id（decode）时仍用原 kernel。

验证：单元测试与原 kernel 输出完全一致（EP 4/12/16、M 1–20000、uniform/zipf/balanced、含 padding 行）；
整层（`TritonExperts.apply`）开/关两项优化输出逐位相同，eager 和 CUDA graph replay 都验证过。

## P2：热点 expert 沿 intermediate 维切到整个 EP 组
all-gather dispatch 下每个 rank 都有全部 token，MoE 之后本来就有 reduce-scatter 求和。
所以 rank r 可以只算热点 expert e 的第 r 份 intermediate 列（SiLU-and-mul 按列独立，
down projection 是对列求和），各 rank 的部分和由已有的 reduce-scatter 加起来，**不需要新的通信，也不改路由**。

- vLLM 侧（`fused_moe/ep_hot_split.py`、`experts/triton_moe.py`）：owner 的常规路径去掉热点 expert；
  每个 rank 再对热点 slot 跑一次 gate-up GEMM + 激活 + down GEMM（权重是 [h, 2I/P, K] 和 [h, K, I/P] 的切片），
  写进同一个 `intermediate_cache3` 的不同行，最后一次 `moe_sum` 一起求和。workspace 复用，不增加激活显存。
- 只对 gathered token ≥ `MOE_EP_HOT_SPLIT_MIN_TOKENS`（默认 4096）的 batch 生效：decode 是内存带宽受限，
  切分只会多出 kernel launch。
- 计划（`moe_optimization/hot_split_plan.py`）：用 stats run 记录的每层 expert 负载（只看 prefill 大小的 step），
  贪心地把最忙 rank 的最热 expert 拆出去，保留 max rank 负载最低的前缀。每个拆分 slot 的代价按
  1/P + 0.01（输入/输出行的访存不随切分减少；按 A100 算术强度估计）。EP4 最多 8 个/层（切片显存约 0.9 GB），
  其它最多 16 个/层。是静态、profile-guided 的计划（与 EPLB 用历史负载相同的思路）。
- 权重切片：`moe_optimization/vllm_plugin.py` 在模型加载后直接从 safetensors 读每个 rank 需要的切片
  （`MOE_EP_HOT_SPLIT=<plan.json>`）。

模型预测（每层 max/mean rank 负载，prefill，平均 48 层）：

| GPU | natural | zipf_1.0 | zipf_1.5 |
|---|---|---|---|
| 4 | 1.12 → 1.02 | 1.35 → 1.03 | 1.48 → 1.05 |
| 8 | 1.24 → 1.05 | 1.77 → 1.05 | 2.05 → 1.05 |
| 12 | 1.44 → 1.09 | 2.19 → 1.09 | 2.59 → 1.09 |
| 16 | 1.52 → 1.12 | 2.57 → 1.12 | 3.14 → 1.13 |

验证：单卡模拟全部 P 个 rank，比较 reduce-scatter 的结果（各 rank 输出之和）：开/关 P2 的相对误差约 4e-3，
即 bf16 部分和的舍入（漏算一个切片会是 O(1) 的误差）。

## 结果
（待 `results/compare/` 跑完后填写：吞吐、相对 vLLM/SGLang 的比值、各 variant 的 headroom、GSM8K。）
