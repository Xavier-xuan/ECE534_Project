"""SGLang's Triton fused_moe on the slowest EP rank: the SGLang counterpart of
bench/moe_kernel_analysis.py, with the same routing, seed and ranks.

SGLang with DP attention and no all-to-all backend runs the MoE on all
gathered tokens; ids of experts on other ranks are mapped to -1 before
fused_experts (token_dispatcher/standard.py), which then filters them.
Run in envs/sglang:
  python bench/sglang_kernel_analysis.py --out results/kernel_login/sglang_kernel_analysis.csv
"""

import argparse
import csv
import os

import numpy as np
import torch

from routing_control.strategies import ZipfSampler, balanced_topk_ids
from sglang.srt.distributed.parallel_state import (
    init_distributed_environment, initialize_model_parallel)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    fused_experts)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import publish_build_topology

GLOBAL_E, TOP_K, HIDDEN, INTER = 128, 8, 2048, 768
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_ids(strategy: str, m: int, ep: int, layer: int) -> torch.Tensor:
    if strategy == "balanced":
        return balanced_topk_ids(m, GLOBAL_E, TOP_K, "cuda")
    if strategy.startswith("zipf_"):
        return ZipfSampler(float(strategy[5:])).topk_ids(
            m, GLOBAL_E, TOP_K, layer, "cuda")
    assert strategy == "natural"
    path = os.path.join(PROJ, "results/e2e/vllm", f"ngpu{ep}", "natural",
                        "expert_counts_rank0.npz")
    counts = np.load(path)["counts"].astype(np.float64).sum(axis=0)[layer]
    log_p = torch.tensor(np.log(counts + 1.0), device="cuda",
                         dtype=torch.float32)
    u = torch.rand(m, GLOBAL_E, device="cuda").clamp_(1e-10, 1.0 - 1e-7)
    return torch.topk(log_p - torch.log(-torch.log(u)), TOP_K, dim=-1).indices


def kernel_times(run, reps: int) -> tuple[float, float]:
    """(gemm_us, other_us) of one call, fastest of `reps` (shared GPU)."""
    run()
    torch.cuda.synchronize()
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            run()
        torch.cuda.synchronize()
    events = sorted((e.time_range.start, e.name, e.device_time)
                    for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA)
    per_call = len(events) // reps
    assert per_call * reps == len(events), (len(events), reps)
    gemm, other = [], []
    for i in range(reps):
        call = events[i * per_call:(i + 1) * per_call]
        gemm.append(sum(t for _, n, t in call if "fused_moe_kernel" in n))
        other.append(sum(t for _, n, t in call if "fused_moe_kernel" not in n))
    return min(gemm), min(other)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+",
                   default=["4:416", "4:8192", "16:1664", "16:32768"])
    p.add_argument("--strategies", nargs="+",
                   default=["balanced", "natural", "zipf_1.0", "zipf_1.5"])
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    # fused_experts reads global server args and the (size-1) TP group, set
    # up as in SGLang's own benchmark_sglang_fused_moe_triton.py.
    set_global_server_args_for_scheduler(
        ServerArgs(model_path="Qwen/Qwen3-30B-A3B", tp_size=1))
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, backend="nccl",
        distributed_init_method="tcp://127.0.0.1:23457")
    publish_build_topology()
    initialize_model_parallel()
    torch.manual_seed(0)  # same draw order as moe_kernel_analysis.py
    rows, weights = [], {}
    for case in args.cases:
        ep, m = map(int, case.split(":"))
        # 128 % ep != 0 (EP12): SGLang adds redundant slots, n_local per rank;
        # with trivial placement and no dispatch algorithm, logical id e stays
        # physical id e, so the redundant slots on the last rank get no tokens.
        n_local = -(-GLOBAL_E // ep)
        x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
        topk_w = torch.rand(m, TOP_K, device="cuda")
        for strategy in args.strategies:
            ids = make_ids(strategy, m, ep, args.layer).to(torch.int32)
            per_expert = torch.bincount(ids.flatten().long(),
                                        minlength=GLOBAL_E).cpu()
            loads = [int(per_expert[r * n_local:(r + 1) * n_local].sum())
                     for r in range(ep)]  # slices past 128 are short
            order = np.argsort(loads)
            for role, rank in (("slowest", int(order[-1])),
                               ("median", int(order[len(order) // 2]))):
                if n_local not in weights:
                    weights[n_local] = (
                        torch.randn(n_local, 2 * INTER, HIDDEN, device="cuda",
                                    dtype=torch.bfloat16) * 0.05,
                        torch.randn(n_local, HIDDEN, INTER, device="cuda",
                                    dtype=torch.bfloat16) * 0.05)
                w1, w2 = weights[n_local]
                mapping = torch.full((GLOBAL_E,), -1, dtype=torch.int32,
                                     device="cuda")
                start = rank * n_local
                count = min(n_local, GLOBAL_E - start)
                mapping[start:start + count] = torch.arange(
                    count, dtype=torch.int32, device="cuda")
                local_ids = mapping[ids.long()]
                topk_output = StandardTopKOutput(topk_w, local_ids, None)
                config = MoeRunnerConfig(
                    num_experts=GLOBAL_E, num_local_experts=n_local,
                    hidden_size=HIDDEN, intermediate_size_per_partition=INTER,
                    top_k=TOP_K, params_dtype=torch.bfloat16, inplace=False)
                gemm, other = kernel_times(
                    lambda: fused_experts(x, w1, w2, topk_output, config),
                    args.reps)
                row = {"ep": ep, "tokens": m, "strategy": strategy,
                       "role": role, "rank": rank, "pairs": loads[rank],
                       "load_vs_mean": loads[rank] / (sum(loads) / ep),
                       "gemm_us": gemm, "glue_us": other}
                rows.append(row)
                print(f"ep={ep:>2} M={m:>6} {strategy:<9} {role:<7} "
                      f"load={row['load_vs_mean']:4.2f}x gemm={gemm:8.1f}us "
                      f"glue={other:7.1f}us total={gemm + other:8.1f}us",
                      flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
