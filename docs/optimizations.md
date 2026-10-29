# 优化方案实现与验证

代码：vLLM 分支 `src/vllm`（`moe-imbalance`，基于 v0.32.0，补丁在 `patches/vllm/`）。
所有开关都是环境变量，同一份安装可以跑 baseline 和优化版本。

部署配置：官方默认的 DEP（数据并行 attention + EP），其它参数都用框架默认值，不调参
（`slurm/serve_vllm.sh`、`slurm/serve_sglang.sh`）。

## 对比方式
`slurm/compare_sweep.sbatch`：同一个作业里依次跑 vLLM baseline、vLLM + 优化、SGLang baseline，
5 种路由，每种 2 次 × 每卡 200 条。结果在 `results/compare/<variant>/<framework>/ngpu<N>/<strategy>/`，
用 `python bench/compare_summary.py` 汇总（相对 vLLM 和 SGLang baseline 的比值）。
SGLang 要求 128 能被 EP 整除，12 卡时加 4 个冗余 expert 槽位（每 rank 11 个）。

## P1：EP 下 MoE glue 只处理本地行（已实现，待端到端测试）
baseline profile（16 卡 prefill，每 step）：`act_and_mul` 158 ms、`moe_sum` 28 ms、
`moe_align_block_size` 27 ms，fused_moe GEMM 本身约 146 ms。

- **`MOE_EP_LOCAL_ACTIVATION=1`**（`fused_moe/ep_local_activation.py`）：SiLU-and-mul 只遍历
  `sorted_token_ids` 里的行。与 vLLM 的 `act_and_mul` 逐位相同。SGLang 已有类似的行过滤，
  所以这一项是让 vLLM 补上，不算新方法。
- **`MOE_EP_LOCAL_ALIGN=1`**（`fused_moe/ep_local_align.py`）：vLLM 的 `moe_align_block_size`
  只用一个 thread block 计数，改成多 block 的 Triton 实现。

验证：与原 kernel 输出一致；整层开/关输出逐位相同（eager 和 CUDA graph）。

P1 不针对不均衡，作用是给后续工作一个更强的 vLLM baseline。

## 主线：重写 fused_moe 分组 GEMM，使负载倾斜时依然高效（P4，进行中）
依据（baseline，单卡 kernel 测试，EP4 一层）：prefill 大小的 batch 下，最慢 rank 的 fused_moe
在 zipf_1.0 / 1.5 时是均衡时的 1.30× / 1.38×，其它 rank 都在等它；均衡时也只有约 36% 的 BF16 峰值。

方向（先用 Triton）：
1. 按 expert 负载选 tile：热门 expert 用大 tile，冷门 expert 用小 tile，减少 padding；
2. persistent 调度：tile 按工作量均衡地分给 SM，避免热门 expert 的 tile 拖尾；
3. 把 SiLU-and-mul 融进第一个 GEMM 的 epilogue，把加权求和融进第二个 GEMM，去掉单独的 glue kernel。

验证：先单卡测最慢 rank 的真实 token 分布（natural、zipf），对比原 kernel 和 roofline；
kernel 明显变快后再进 vLLM 跑端到端，与 vLLM、SGLang baseline 比。

## 结果
（待填写）
