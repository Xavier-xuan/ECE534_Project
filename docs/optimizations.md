# 优化方案实现与验证

代码：vLLM 分支 `src/vllm`（`moe-imbalance`，基于 v0.32.0，补丁 `patches/vllm/moe-imbalance.patch`）。
所有开关都是环境变量，同一份安装可以跑 baseline 和优化版本。

约束：部署用官方默认的 DEP，其它参数用框架默认值；token 的路由、分配、跨卡分发/汇总都不动，
只改 kernel 内部怎么算完分给它的工作。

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

## 试过但放弃的
- **更大的 tile**（128×256 等）：最慢卡的 GEMM 不变（约 2.9 ms），瓶颈不在 tile 大小。
- **把 SiLU-and-mul 融进第一个 GEMM**：每步两次 `tl.dot`（gate、up）比不融合慢 100–700 µs，
  超过省下的激活时间；把 gate/up 拼成一次 `tl.dot` 的写法更慢且结果不对。A100 上的 Triton 不划算。

## 上限
token 调度不动，最慢那张卡的计算量就固定了（16 卡 zipf_1.5 时是平均的 3.24 倍）。kernel 只能让它
每单位工作更快：同样大小的稠密 GEMM，cuBLAS 在这张卡上约 0.67 峰值，改写后的 GEMM1 约 0.60、
GEMM2 约 0.50。剩下的空间主要在 GEMM2 和求和（已在内存带宽上限，只能靠融合）。

## 端到端（待跑）
`slurm/compare_sweep.sbatch`：同一作业里跑 vLLM baseline、vLLM + 改写 kernel（`optimized`）、
SGLang baseline，5 种路由，2 次 × 每卡 200 条；先 4 卡、再 16 卡。
`slurm/validate_optimizations.sh`：GSM8K 准确率（baseline vs 改写后）。
