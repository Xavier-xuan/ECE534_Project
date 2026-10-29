"""Where vLLM's fused_moe spends time on the slowest EP rank, per kernel.

One MoE layer under DP+EP with all-gather dispatch, emulated on one GPU: the
rank sees all M gathered tokens and computes its own experts (expert_map).
For each (EP size, M, routing) the most loaded rank and a median rank are
profiled; every kernel launched by TritonExperts.apply is timed with the torch
profiler, taking the fastest of --reps calls. Reported per rank:
  gemm_us       the two expert GEMM launches
  glue_us       everything else (alignment, activation, moe_sum, ...)
  roofline_us   max(FLOPs / 312 TFLOP/s, weight + activation bytes / 1555 GB/s)
                for the two GEMMs; gemm_eff = roofline_us / gemm_us
  grid          programs launched per GEMM vs programs that have work
Routing "natural" samples top-k from the per-expert load of one layer recorded
in a serving run (results/e2e/vllm/ngpu<EP>/natural/expert_counts_rank0.npz).

  python bench/moe_kernel_analysis.py --out results/kernel_login/analysis.csv
"""

import argparse
import csv
import os
import numpy as np
import torch
from triton import cdiv

from vllm.model_executor.layers.fused_moe.experts import triton_moe
from moe_kernel_bench import (BYTES_PER_EXPERT, FLOP_PER_PAIR, GLOBAL_E,
                              HIDDEN, INTER, PEAK_GBPS, PEAK_TFLOPS, TOP_K,
                              expert_ranges, make_ids, make_runner)
from vllm.model_executor.layers.fused_moe.fused_moe import (
    try_get_optimal_moe_config)

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def natural_ids(m: int, ep: int, layer: int) -> torch.Tensor:
    """Top-k without replacement from one layer's recorded expert loads."""
    path = os.path.join(PROJ, "results/e2e/vllm", f"ngpu{ep}", "natural",
                        "expert_counts_rank0.npz")
    counts = np.load(path)["counts"].astype(np.float64).sum(axis=0)[layer]
    log_p = torch.tensor(np.log(counts + 1.0), device="cuda",
                         dtype=torch.float32)
    u = torch.rand(m, GLOBAL_E, device="cuda").clamp_(1e-10, 1.0 - 1e-7)
    return torch.topk(log_p - torch.log(-torch.log(u)), TOP_K, dim=-1).indices


def kernel_times(run, reps: int) -> tuple[float, float]:
    """(gemm_us, glue_us) of one apply(): the fastest of `reps` calls.

    The login-node GPU is shared; other users' kernels only ever add time, so
    the minimum over many calls is the uncontended time.
    """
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
    gemm, glue = [], []
    for i in range(reps):
        call = events[i * per_call:(i + 1) * per_call]
        gemm.append(sum(t for _, n, t in call if _is_gemm(n)))
        glue.append(sum(t for _, n, t in call if not _is_gemm(n)))
    return min(gemm), min(glue)


def _is_gemm(name: str) -> bool:
    return "fused_moe_kernel" in name or "persistent_moe_gemm" in name


def roofline_us(pairs: int, active: int, m: int) -> float:
    flops = pairs * FLOP_PER_PAIR
    # weights of active experts, gathered input rows once per local slot,
    # intermediate write+read, output rows
    bytes_ = (active * BYTES_PER_EXPERT
              + pairs * (HIDDEN + 2 * (2 * INTER) + 2 * INTER + HIDDEN) * 2)
    return max(flops / (PEAK_TFLOPS * 1e6), bytes_ / (PEAK_GBPS * 1e3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+",
                   default=["4:416", "4:8192", "16:1664", "16:32768"],
                   help="ep_size:gathered_tokens")
    p.add_argument("--strategies", nargs="+",
                   default=["balanced", "natural", "zipf_1.0", "zipf_1.5"])
    p.add_argument("--layer", type=int, default=24,
                   help="layer whose recorded load / zipf permutation is used")
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--flags", nargs="*", default=[],
                   help="triton_moe module flags to turn on, e.g. "
                        "EP_PERSISTENT_GEMM EP_LOCAL_ACTIVATION EP_LOCAL_ALIGN")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    for flag in args.flags:
        assert hasattr(triton_moe, flag), flag
        setattr(triton_moe, flag, True)
    torch.manual_seed(0)
    rows = []
    weights, runners = {}, {}
    for case in args.cases:
        ep, m = map(int, case.split(":"))
        ranges = expert_ranges(ep)
        x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
        topk_w = torch.rand(m, TOP_K, device="cuda")
        for strategy in args.strategies:
            ids = (natural_ids(m, ep, args.layer) if strategy == "natural"
                   else make_ids(strategy, m, args.layer)).to(torch.int32)
            per_expert = torch.bincount(ids.flatten().long(),
                                        minlength=GLOBAL_E).cpu()
            loads = [int(per_expert[s:s + n].sum()) for s, n in ranges]
            order = np.argsort(loads)
            picks = {"slowest": int(order[-1]), "median": int(order[len(order) // 2])}
            for role, rank in picks.items():
                start, n = ranges[rank]
                if n not in weights:
                    weights[n] = (
                        torch.randn(n, 2 * INTER, HIDDEN, device="cuda",
                                    dtype=torch.bfloat16) * 0.05,
                        torch.randn(n, HIDDEN, INTER, device="cuda",
                                    dtype=torch.bfloat16) * 0.05)
                    runners[n] = make_runner("modular", n)
                w1, w2 = weights[n]
                emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32,
                                  device="cuda")
                emap[start:start + n] = torch.arange(n, dtype=torch.int32,
                                                     device="cuda")
                runner = runners[n]
                gemm, glue = kernel_times(
                    lambda: runner(x, w1, w2, topk_w, ids, emap), args.reps)
                local = per_expert[start:start + n]
                pairs, active = int(local.sum()), int((local > 0).sum())
                roof = roofline_us(pairs, active, m)
                config = try_get_optimal_moe_config(w1.size(), w2.size(), TOP_K,
                                                    None, m)
                bm = config["BLOCK_SIZE_M"]
                em = m * TOP_K + GLOBAL_E * (bm - 1)
                if m * TOP_K < GLOBAL_E:
                    em = min(m * TOP_K * bm, em)
                padded = int(sum(cdiv(int(c), bm) * bm for c in local))
                row = {"ep": ep, "tokens": m, "strategy": strategy,
                       "role": role, "rank": rank, "pairs": pairs,
                       "load_vs_mean": loads[rank] / (sum(loads) / ep),
                       "active_experts": active, "gemm_us": gemm,
                       "glue_us": glue, "roofline_us": roof,
                       "gemm_eff": roof / gemm if gemm else 0.0,
                       "block_m": bm, "grid_m_blocks": cdiv(em, bm),
                       "busy_m_blocks": padded // bm,
                       "padding": 1 - pairs / padded if padded else 0.0}
                rows.append(row)
                print(f"ep={ep:>2} M={m:>6} {strategy:<9} {role:<7} "
                      f"load={row['load_vs_mean']:4.2f}x pairs={pairs:>6} "
                      f"active={active:>2} gemm={gemm:8.1f}us "
                      f"glue={glue:7.1f}us eff={row['gemm_eff']:5.2f} "
                      f"BM={bm} m_blocks {row['busy_m_blocks']}/"
                      f"{row['grid_m_blocks']} pad={row['padding']:.2f}",
                      flush=True)
        del x, topk_w
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
