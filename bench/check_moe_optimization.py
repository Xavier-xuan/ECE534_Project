"""Correctness and single-GPU timing of a fused_moe optimization vs baseline.

For one MoE layer under DP+EP with all-gather dispatch (all M gathered tokens,
global top-k ids, this rank's experts via expert_map), runs TritonExperts.apply
with the optimization off and on, for every EP rank:
  max_abs, mismatch   output difference (mismatch = fraction of elements that
                      differ at all; expected ~0 for a pure data-movement change)
  base_us, opt_us     max over ranks (the layer waits for the slowest rank)

Optimizations (module flags toggled in-process, so both run in one build):
  local_activation    MOE_EP_LOCAL_ACTIVATION (ep_local_activation.py)
  local_align         MOE_EP_LOCAL_ALIGN (ep_local_align.py)
  local_glue          both
  persistent_gemm     MOE_EP_PERSISTENT_GEMM (ep_persistent_moe.py)
  all                 all of the above
"""

import argparse
import csv
import os

import torch
from triton.testing import do_bench_cudagraph

from moe_kernel_bench import (GLOBAL_E, HIDDEN, INTER, TOP_K, expert_ranges,
                              make_ids, make_runner)
from vllm.model_executor.layers.fused_moe.experts import triton_moe

FLAGS = {
    "local_activation": ["EP_LOCAL_ACTIVATION"],
    "local_align": ["EP_LOCAL_ALIGN"],
    "local_glue": ["EP_LOCAL_ACTIVATION", "EP_LOCAL_ALIGN"],
    "persistent_gemm": ["EP_PERSISTENT_GEMM"],
    "all": ["EP_LOCAL_ACTIVATION", "EP_LOCAL_ALIGN", "EP_PERSISTENT_GEMM",
            "EP_FUSED_DECODE_ACTIVATION"],
    "fused_decode_activation": ["EP_FUSED_DECODE_ACTIVATION"],
}


def set_flag(name: str, on: bool) -> None:
    for flag in FLAGS[name]:
        setattr(triton_moe, flag, on)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--optimization", choices=list(FLAGS),
                   default="local_glue")
    p.add_argument("--ep-sizes", type=int, nargs="+", default=[4, 8, 12, 16])
    p.add_argument("--tokens-per-rank", type=int, nargs="+",
                   default=[1, 16, 104, 1024, 8192],
                   help="gathered M = tokens_per_rank * ep_size")
    p.add_argument("--strategies", nargs="+",
                   default=["balanced", "uniform", "zipf_1.0"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(0)
    rows = []
    for ep in args.ep_sizes:
        ranges = expert_ranges(ep)
        weights, runners = {}, {}
        for n_local in {n for _, n in ranges}:
            weights[n_local] = (
                torch.randn(n_local, 2 * INTER, HIDDEN, device="cuda",
                            dtype=torch.bfloat16) * 0.05,
                torch.randn(n_local, HIDDEN, INTER, device="cuda",
                            dtype=torch.bfloat16) * 0.05)
            runners[n_local] = make_runner("modular", n_local)
        for per_rank in args.tokens_per_rank:
            m = per_rank * ep
            x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
            topk_w = torch.rand(m, TOP_K, device="cuda")
            for strategy in args.strategies:
                ids = make_ids(strategy, m, 0).to(torch.int32)
                result = {"ep": ep, "tokens": m, "strategy": strategy,
                          "max_abs": 0.0, "mismatch": 0.0,
                          "base_us": 0.0, "opt_us": 0.0}
                for start, n_local in ranges:
                    emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32,
                                      device="cuda")
                    emap[start:start + n_local] = torch.arange(
                        n_local, dtype=torch.int32, device="cuda")
                    w1, w2 = weights[n_local]
                    runner = runners[n_local]
                    outs, times = [], []
                    for on in (False, True):
                        set_flag(args.optimization, on)
                        runner(x, w1, w2, topk_w, ids, emap)
                        outs.append(runner.output(m).clone())
                        # do_bench_cudagraph runs on its own stream without
                        # waiting on this one; both share the workspaces.
                        torch.cuda.synchronize()
                        times.append(1e3 * do_bench_cudagraph(
                            lambda: runner(x, w1, w2, topk_w, ids, emap),
                            rep=30))
                        torch.cuda.synchronize()
                    diff = (outs[0].float() - outs[1].float()).abs()
                    result["max_abs"] = max(result["max_abs"],
                                            diff.max().item())
                    result["mismatch"] = max(result["mismatch"],
                                             (diff > 0).float().mean().item())
                    result["base_us"] = max(result["base_us"], times[0])
                    result["opt_us"] = max(result["opt_us"], times[1])
                rows.append(result)
                print(f"ep={ep:>2} M={m:>6} {strategy:<9} "
                      f"base={result['base_us']:9.1f}us "
                      f"opt={result['opt_us']:9.1f}us "
                      f"speedup={result['base_us'] / result['opt_us']:5.2f} "
                      f"max_abs={result['max_abs']:.2e} "
                      f"mismatch={result['mismatch']:.2e}", flush=True)
            del x, topk_w
        del weights, runners
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
