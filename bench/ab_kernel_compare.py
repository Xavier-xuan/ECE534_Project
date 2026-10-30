"""Interleaved A/B timing of one MoE layer on the slowest EP rank: by default
vLLM's kernels (A) vs the rewritten ones (B), or any two flag sets
(--a / --b), alternating every round in one process so that GPU clock or temperature drift (or other users of a shared GPU) affects both
sides alike. Reports, per case, the median over rounds of each side's time
(fastest of --calls calls within a round) and the median per-round ratio.

  python bench/ab_kernel_compare.py --cases 4:8192 16:1664 --rounds 15
"""

import argparse
import statistics as st

import torch

from moe_kernel_bench import (GLOBAL_E, HIDDEN, INTER, TOP_K, expert_ranges,
                              make_ids, make_runner)
from moe_kernel_analysis import natural_ids
from vllm.model_executor.layers.fused_moe.experts import triton_moe

REWRITTEN = ("EP_PERSISTENT_GEMM", "EP_LOCAL_ACTIVATION", "EP_LOCAL_ALIGN",
             "EP_FUSED_DECODE_ACTIVATION")
EXPERIMENTAL = ()
MODULES = {"triton_moe": triton_moe}


# Integer settings that --a / --b may override as NAME=value; reset to these.
DEFAULT_VALUES = {
    "EP_PERSISTENT_GEMM_MIN_NUMEL": triton_moe.EP_PERSISTENT_GEMM_MIN_NUMEL,
    "EP_LOCAL_ACTIVATION_MIN_NUMEL": triton_moe.EP_LOCAL_ACTIVATION_MIN_NUMEL,
    "EP_LOCAL_ALIGN_MIN_NUMEL": triton_moe.EP_LOCAL_ALIGN_MIN_NUMEL,
}


def apply(flags: list[str]) -> None:
    """Turn the given flags on and every other known flag off. A flag is a
    triton_moe attribute or "module:ATTR" (module in MODULES); NAME=value sets
    one of DEFAULT_VALUES, which otherwise keep their defaults."""
    known = [f"triton_moe:{f}" for f in REWRITTEN + EXPERIMENTAL]
    values = dict(DEFAULT_VALUES)
    switches = set()
    for f in flags:
        if "=" in f:
            name, value = f.split("=")
            assert name in values, name
            values[name] = int(value)
        else:
            switches.add(f if ":" in f else f"triton_moe:{f}")
    for name in known:
        module, attr = name.split(":")
        setattr(MODULES[module], attr, name in switches)
    for name, value in values.items():
        setattr(triton_moe, name, value)


def fastest_us(run, calls: int) -> float:
    best = float("inf")
    for _ in range(calls):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        end.synchronize()
        best = min(best, start.elapsed_time(end) * 1e3)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["4:8192", "16:1664", "16:32768"])
    p.add_argument("--strategies", nargs="+",
                   default=["balanced", "natural", "zipf_1.0", "zipf_1.5"])
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--calls", type=int, default=5)
    p.add_argument("--a", nargs="*", default=[],
                   help="flags of side A (default: vLLM's kernels)")
    p.add_argument("--b", nargs="*", default=list(REWRITTEN),
                   help="flags of side B (default: the rewritten kernels)")
    args = p.parse_args()

    torch.manual_seed(0)  # same draw order as moe_kernel_analysis.py
    print("ep  tokens strategy  load      A_us         B_us  A/B(median per round)")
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
            rank = max(range(ep), key=lambda r: loads[r])
            start, n = ranges[rank]
            emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32, device="cuda")
            emap[start:start + n] = torch.arange(n, dtype=torch.int32,
                                                 device="cuda")
            w1 = torch.randn(n, 2 * INTER, HIDDEN, device="cuda",
                             dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(n, HIDDEN, INTER, device="cuda",
                             dtype=torch.bfloat16) * 0.05
            runner = make_runner("modular", n)

            def run():
                runner(x, w1, w2, topk_w, ids, emap)

            for flags in (args.a, args.b):  # compile both paths before timing
                apply(flags)
                run()
            torch.cuda.synchronize()
            base, new, ratio = [], [], []
            for _ in range(args.rounds):
                apply(args.a)
                b = fastest_us(run, args.calls)
                apply(args.b)
                r = fastest_us(run, args.calls)
                base.append(b)
                new.append(r)
                ratio.append(b / r)
            apply([])
            print(f"{ep:>2} {m:>7} {strategy:<9} {loads[rank] / (sum(loads) / ep):4.2f}x "
                  f"{st.median(base):8.0f} {st.median(new):12.0f} "
                  f"{st.median(ratio):8.2f}", flush=True)
            del w1, w2, runner
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
