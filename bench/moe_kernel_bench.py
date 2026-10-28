"""Single-GPU timing of vLLM's Triton fused_moe for each EP rank under skew.

Mirrors one MoE layer of DP+EP serving with all-gather dispatch: a rank sees
all M gathered tokens with global top-k ids over 128 experts and computes only
its own experts (expert_map). For each (EP size, M, strategy) we time every
rank's expert_map on the same ids. Layer MoE time under EP ~ max over ranks.

--path modular (default) calls TritonExperts.apply, the code serving runs
(remote slots dropped at alignment, pad-aware moe_sum). --path free calls the
fused_experts function, which also zero-fills and sums every M*topk row.

Output: one CSV row per rank plus a printed summary
  max_us / mean_us   kernel-level straggler factor
  vs_balanced        max_us / max_us of balanced routing at the same M
  tflops, gbps       of the slowest rank, against A100 roofline
"""

import argparse
import csv
import os

import torch
from triton.testing import do_bench_cudagraph

from routing_control.strategies import ZipfSampler, balanced_topk_ids
from vllm.model_executor.layers.fused_moe import fused_experts

GLOBAL_E, TOP_K, HIDDEN, INTER = 128, 8, 2048, 768
PEAK_TFLOPS, PEAK_GBPS = 312.0, 1555.0          # A100-40GB BF16 dense, HBM
FLOP_PER_PAIR = 2 * HIDDEN * 2 * INTER + 2 * INTER * HIDDEN
BYTES_PER_EXPERT = (2 * INTER * HIDDEN + HIDDEN * INTER) * 2


def expert_ranges(ep_size: int) -> list[tuple[int, int]]:
    """vLLM linear placement (expert_map_manager.determine_expert_map)."""
    base, rem = divmod(GLOBAL_E, ep_size)
    return [(r * base + min(r, rem), base + (1 if r < rem else 0))
            for r in range(ep_size)]


def make_runner(path: str, n_local: int):
    """Returns run(x, w1, w2, topk_w, ids, emap) for one rank's experts."""
    if path == "free":
        return lambda x, w1, w2, tw, ids, emap: fused_experts(
            x, w1, w2, tw, ids, global_num_experts=GLOBAL_E, expert_map=emap)

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG, FusedMoEConfig, FusedMoEParallelConfig,
        RoutingMethodType)
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts)
    experts = TritonExperts(
        FusedMoEConfig(
            num_experts=GLOBAL_E, experts_per_token=TOP_K, hidden_dim=HIDDEN,
            intermediate_size=2 * INTER, num_local_experts=n_local,
            num_logical_experts=GLOBAL_E, activation=MoEActivation.SILU,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            in_dtype=torch.bfloat16, routing_method=RoutingMethodType.TopK,
            device="cuda"),
        FUSED_MOE_UNQUANTIZED_CONFIG)
    buffers = {}

    def run(x, w1, w2, tw, ids, emap):
        m = x.shape[0]
        if m not in buffers:
            ws13, ws2, out = experts.workspace_shapes(
                m, 2 * INTER, HIDDEN, TOP_K, GLOBAL_E, n_local, None,
                MoEActivation.SILU)
            buffers[m] = [torch.empty(shape, device="cuda",
                                      dtype=torch.bfloat16)
                          for shape in (ws13, ws2, out)]
        ws13, ws2, out = buffers[m]
        experts.apply(out, x, w1, w2, tw, ids, MoEActivation.SILU, GLOBAL_E,
                      emap, None, None, ws13, ws2, None, False)

    run.output = lambda m: buffers[m][2]  # last result for M tokens
    run.experts = experts
    return run


def make_ids(strategy: str, m: int, layer_id: int) -> torch.Tensor:
    if strategy == "balanced":
        return balanced_topk_ids(m, GLOBAL_E, TOP_K, "cuda")
    if strategy == "uniform":
        return torch.rand(m, GLOBAL_E, device="cuda").topk(TOP_K).indices
    if strategy.startswith("zipf_"):
        return ZipfSampler(float(strategy[5:])).topk_ids(
            m, GLOBAL_E, TOP_K, layer_id, "cuda")
    raise ValueError(strategy)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep-sizes", type=int, nargs="+", default=[4, 8, 12, 16])
    p.add_argument("--tokens", type=int, nargs="+",
                   default=[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument("--strategies", nargs="+",
                   default=["balanced", "uniform", "zipf_0.5", "zipf_1.0",
                            "zipf_1.5"])
    p.add_argument("--layer-id", type=int, default=0,
                   help="which layer's zipf expert permutation to use")
    p.add_argument("--path", choices=["modular", "free"], default="modular")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(0)
    weights = {}  # local expert count -> (w1, w2)
    runners = {}  # local expert count -> run()
    rows = []
    for ep in args.ep_sizes:
        ranges = expert_ranges(ep)
        for n_local in {n for _, n in ranges}:
            if n_local not in weights:
                weights[n_local] = (
                    torch.randn(n_local, 2 * INTER, HIDDEN, device="cuda",
                                dtype=torch.bfloat16) * 0.02,
                    torch.randn(n_local, HIDDEN, INTER, device="cuda",
                                dtype=torch.bfloat16) * 0.02)
                runners[n_local] = make_runner(args.path, n_local)
        for m in args.tokens:
            x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
            topk_w = torch.full((m, TOP_K), 1.0 / TOP_K, device="cuda")
            for strategy in args.strategies:
                ids = make_ids(strategy, m, args.layer_id).to(torch.int32)
                per_expert = torch.bincount(ids.flatten().long(),
                                            minlength=GLOBAL_E)
                for rank, (start, n_local) in enumerate(ranges):
                    emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32,
                                      device="cuda")
                    emap[start:start + n_local] = torch.arange(
                        n_local, dtype=torch.int32, device="cuda")
                    w1, w2 = weights[n_local]
                    runner = runners[n_local]

                    def run():
                        runner(x, w1, w2, topk_w, ids, emap)

                    ms = do_bench_cudagraph(run, rep=50)
                    local = per_expert[start:start + n_local]
                    rows.append({
                        "ep": ep, "tokens": m, "strategy": strategy,
                        "rank": rank, "n_local": n_local, "us": ms * 1e3,
                        "pairs": int(local.sum()),
                        "active": int((local > 0).sum()),
                    })
            summarize(rows, ep, m)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, ep, m):
    sel = [r for r in rows if r["ep"] == ep and r["tokens"] == m]
    by_s = {}
    for r in sel:
        by_s.setdefault(r["strategy"], []).append(r)
    bal = max(r["us"] for r in by_s.get("balanced", sel))
    for s, rs in by_s.items():
        slow = max(rs, key=lambda r: r["us"])
        mean = sum(r["us"] for r in rs) / len(rs)
        tflops = slow["pairs"] * FLOP_PER_PAIR / slow["us"] / 1e6
        gbps = slow["active"] * BYTES_PER_EXPERT / slow["us"] / 1e3
        print(f"ep={ep:>2} M={m:>5} {s:<9} max={slow['us']:8.1f}us "
              f"max/mean={slow['us'] / mean:5.2f} vs_bal={slow['us'] / bal:5.2f} "
              f"slowest: pairs={slow['pairs']:>6} active={slow['active']:>3} "
              f"{tflops:6.1f} TFLOPs ({100 * tflops / PEAK_TFLOPS:4.1f}%) "
              f"{gbps:6.0f} GB/s ({100 * gbps / PEAK_GBPS:4.1f}%)", flush=True)


if __name__ == "__main__":
    main()
