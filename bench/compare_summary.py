"""Throughput of every variant against both baselines, per (ngpu, strategy).

Reads results/compare/<variant>/<framework>/ngpu<N>/<strategy>/run*.json
(slurm/compare_sweep.sbatch). For each row prints mean output tok/s of each
variant and its speedup over the vLLM and the SGLang baseline measured in
the same allocation, plus each variant's imbalance headroom
(balanced / this strategy, same variant), and median TTFT / TPOT. With
request rate inf, TTFT is mostly queueing behind prefill (how fast prefill
drains) and TPOT is the decode step time at full batch.
"""

import argparse
import glob
import os
import statistics as st

from summarize import STRATEGY_ORDER, load

BASELINES = ("vllm", "sglang")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root",
                   default="/pscratch/sd/x/xuanyu/moe_imbalance/results/compare")
    args = p.parse_args()

    tput = {}  # (variant, ngpu, strategy) -> mean output tok/s
    latency = {}  # (variant, ngpu, strategy) -> (median TTFT ms, TPOT ms)
    for vdir in sorted(glob.glob(os.path.join(args.root, "*", "*"))):
        variant = os.path.basename(os.path.dirname(vdir))
        for (ngpu, strategy), runs in load(vdir).items():
            tput[(variant, ngpu, strategy)] = st.mean(
                r["output_throughput"] for r in runs)
            latency[(variant, ngpu, strategy)] = (
                st.mean(r["median_ttft_ms"] for r in runs),
                st.mean(r["median_tpot_ms"] for r in runs))
    variants = sorted({v for v, _, _ in tput},
                      key=lambda v: (v not in BASELINES, BASELINES.index(v)
                                     if v in BASELINES else 0, v))
    order = {s: i for i, s in enumerate(STRATEGY_ORDER)}
    keys = sorted({(n, s) for _, n, s in tput},
                  key=lambda k: (k[0], order.get(k[1], 99)))

    print(f"{'ngpu':>4} {'strategy':<9} " + " ".join(
        f"{v:>22}" for v in variants))
    print(f"{'':>4} {'':<9} " + " ".join(
        f"{'tok/s  /vllm /sglang':>22}" for _ in variants))
    for ngpu, strategy in keys:
        cells = []
        for v in variants:
            t = tput.get((v, ngpu, strategy))
            if t is None:
                cells.append(f"{'-':>22}")
                continue
            ratios = []
            for b in BASELINES:
                base = tput.get((b, ngpu, strategy))
                ratios.append(f"{t / base:6.3f}" if base else f"{'-':>6}")
            cells.append(f"{t:8.0f} {ratios[0]} {ratios[1]:>7}")
        print(f"{ngpu:>4} {strategy:<9} " + " ".join(cells))

    print("\nimbalance headroom (balanced / strategy, same variant)")
    print(f"{'ngpu':>4} {'strategy':<9} " + " ".join(
        f"{v:>16}" for v in variants))
    for ngpu, strategy in keys:
        if strategy == "balanced":
            continue
        cells = []
        for v in variants:
            t = tput.get((v, ngpu, strategy))
            bal = tput.get((v, ngpu, "balanced"))
            cells.append(f"{bal / t:16.3f}" if t and bal else f"{'-':>16}")
        print(f"{ngpu:>4} {strategy:<9} " + " ".join(cells))

    print("\nmedian TTFT (ms) / median TPOT (ms)")
    print(f"{'ngpu':>4} {'strategy':<9} " + " ".join(
        f"{v:>18}" for v in variants))
    for ngpu, strategy in keys:
        cells = []
        for v in variants:
            lat = latency.get((v, ngpu, strategy))
            cells.append(f"{lat[0]:9.0f} /{lat[1]:6.1f}" if lat
                         else f"{'-':>18}")
        print(f"{ngpu:>4} {strategy:<9} " + " ".join(cells))


if __name__ == "__main__":
    main()
