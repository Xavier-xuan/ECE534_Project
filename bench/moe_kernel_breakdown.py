"""Per-kernel time of one MoE layer on the slowest EP rank (fastest of --reps
calls; shared GPU). Kernels listed in launch order.
  python bench/moe_kernel_breakdown.py --case 16:32768 --strategy zipf_1.5 \
      --flags EP_PERSISTENT_GEMM EP_LOCAL_ACTIVATION EP_LOCAL_ALIGN
"""

import argparse

import torch

from moe_kernel_bench import (GLOBAL_E, HIDDEN, INTER, TOP_K, expert_ranges,
                              make_ids, make_runner)
from vllm.model_executor.layers.fused_moe.experts import triton_moe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="16:32768", help="ep_size:gathered_tokens")
    p.add_argument("--strategy", default="zipf_1.5")
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--flags", nargs="*", default=[])
    args = p.parse_args()
    for flag in args.flags:
        setattr(triton_moe, flag, True)
    torch.manual_seed(0)
    ep, m = map(int, args.case.split(":"))
    x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
    topk_w = torch.rand(m, TOP_K, device="cuda")
    ids = make_ids(args.strategy, m, args.layer).to(torch.int32)
    per_expert = torch.bincount(ids.flatten().long(), minlength=GLOBAL_E).cpu()
    ranges = expert_ranges(ep)
    rank = max(range(ep), key=lambda r: int(
        per_expert[ranges[r][0]:ranges[r][0] + ranges[r][1]].sum()))
    start, n = ranges[rank]
    emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32, device="cuda")
    emap[start:start + n] = torch.arange(n, dtype=torch.int32, device="cuda")
    w1 = torch.randn(n, 2 * INTER, HIDDEN, device="cuda",
                     dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(n, HIDDEN, INTER, device="cuda", dtype=torch.bfloat16) * 0.05
    runner = make_runner("modular", n)

    def run():
        runner(x, w1, w2, topk_w, ids, emap)

    run()
    torch.cuda.synchronize()
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(args.reps):
            run()
        torch.cuda.synchronize()
    events = sorted((e.time_range.start, e.name, e.device_time)
                    for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA)
    per_call = len(events) // args.reps
    best = [float("inf")] * per_call
    names = [n for _, n, _ in events[:per_call]]
    for i in range(args.reps):
        for j, (_, _, t) in enumerate(events[i * per_call:(i + 1) * per_call]):
            best[j] = min(best[j], t)
    print(f"ep={ep} M={m} {args.strategy} slowest rank {rank}, "
          f"local slots {int(per_expert[start:start + n].sum())}")
    for name, t in zip(names, best):
        print(f"  {t:8.1f} us  {name[:70]}")
    print(f"  {sum(best):8.1f} us  total")


if __name__ == "__main__":
    main()
