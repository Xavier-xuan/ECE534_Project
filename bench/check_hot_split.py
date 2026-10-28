"""Correctness and single-GPU timing of P2 (hot experts split across EP).

Emulates all P ranks of one MoE layer on one GPU. Per-rank outputs change
under the split (the hot experts' slices move between ranks), so correctness
is checked on what the reduce-scatter produces: the sum over ranks.
  rel_err            max |sum_split - sum_base| / max |sum_base|
  base_us, split_us  slowest rank (the layer waits for it)
The plan comes from this batch's own routing (moe_optimization.hot_split_plan),
i.e. an oracle for a static plan.
"""

import argparse
import csv
import os

import torch
from triton.testing import do_bench_cudagraph

from moe_kernel_bench import (GLOBAL_E, HIDDEN, INTER, TOP_K, expert_ranges,
                              make_ids, make_runner)
from moe_optimization.hot_split_plan import plan_layer
from vllm.model_executor.layers.fused_moe.ep_hot_split import HotSplit


def rank_slices(w13, w2, hot, rank, ep):
    i_s = INTER // ep
    cols = slice(rank * i_s, (rank + 1) * i_s)
    up = slice(INTER + rank * i_s, INTER + (rank + 1) * i_s)
    s13 = torch.stack([torch.cat([w13[e, cols], w13[e, up]]) for e in hot])
    s2 = torch.stack([w2[e][:, cols] for e in hot])
    return s13.contiguous(), s2.contiguous()


def bench(fn):
    torch.cuda.synchronize()  # do_bench_cudagraph uses its own stream
    t = 1e3 * do_bench_cudagraph(fn, rep=30)
    torch.cuda.synchronize()
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep-sizes", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--tokens-per-rank", type=int, nargs="+",
                   default=[1024, 8192])
    p.add_argument("--strategies", nargs="+",
                   default=["balanced", "zipf_0.5", "zipf_1.0", "zipf_1.5"])
    p.add_argument("--max-hot", type=int, default=16)
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(0)
    w13 = torch.randn(GLOBAL_E, 2 * INTER, HIDDEN, device="cuda",
                      dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(GLOBAL_E, HIDDEN, INTER, device="cuda",
                     dtype=torch.bfloat16) * 0.05
    rows = []
    for ep in args.ep_sizes:
        ranges = expert_ranges(ep)
        runners = {n: make_runner("modular", n) for _, n in ranges}
        for per_rank in args.tokens_per_rank:
            m = per_rank * ep
            x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
            topk_w = torch.rand(m, TOP_K, device="cuda")
            for strategy in args.strategies:
                ids = make_ids(strategy, m, 0).to(torch.int32)
                counts = torch.bincount(ids.flatten().long(),
                                        minlength=GLOBAL_E).double()
                hot = plan_layer(counts.cpu().numpy(), ep, args.max_hot)
                sums = [torch.zeros(m, HIDDEN, device="cuda") for _ in range(2)]
                times = [[], []]
                for rank, (start, n) in enumerate(ranges):
                    emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32,
                                      device="cuda")
                    emap[start:start + n] = torch.arange(
                        n, dtype=torch.int32, device="cuda")
                    runner = runners[n]
                    rw13, rw2 = w13[start:start + n], w2[start:start + n]
                    splits = [None]
                    if hot:
                        splits.append(HotSplit(hot, emap,
                                               *rank_slices(w13, w2, hot, rank, ep)))
                    else:
                        splits.append(None)
                    for i, split in enumerate(splits):
                        runner.experts.hot_split = split

                        def run():
                            runner(x, rw13, rw2, topk_w, ids, emap)

                        run()
                        sums[i] += runner.output(m).float()
                        if not args.no_timing:
                            times[i].append(bench(run))
                    runner.experts.hot_split = None
                err = ((sums[1] - sums[0]).abs().max()
                       / sums[0].abs().max()).item()
                row = {"ep": ep, "tokens": m, "strategy": strategy,
                       "num_hot": len(hot), "rel_err": err,
                       "base_us": max(times[0], default=0.0),
                       "split_us": max(times[1], default=0.0),
                       "base_mean_us": sum(times[0]) / max(len(times[0]), 1),
                       "split_mean_us": sum(times[1]) / max(len(times[1]), 1)}
                rows.append(row)
                speedup = (row["base_us"] / row["split_us"]
                           if row["split_us"] else float("nan"))
                print(f"ep={ep:>2} M={m:>6} {strategy:<9} hot={len(hot):>2} "
                      f"rel_err={err:.1e} max: base={row['base_us']:8.1f}us "
                      f"split={row['split_us']:8.1f}us speedup={speedup:5.2f} "
                      f"(mean {row['base_mean_us']:8.1f} -> "
                      f"{row['split_mean_us']:8.1f})", flush=True)
        del runners
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
