"""Throughput table from vllm bench serve result files.

Reads <root>/ngpu<N>/<strategy>/run*.json and prints, per (ngpu, strategy),
mean ± std over runs plus headroom = balanced / this. With several --root, a
later root replaces earlier ones for the same (ngpu, strategy); the src column
says which root each row came from.
"""

import argparse
import glob
import json
import os
import statistics as st

STRATEGY_ORDER = ["balanced", "natural", "zipf_0.5", "zipf_1.0", "zipf_1.5"]


def load(root: str) -> dict:
    rows = {}
    for path in sorted(glob.glob(os.path.join(root, "ngpu*", "*", "run*.json"))):
        strategy = os.path.basename(os.path.dirname(path))
        ngpu = int(os.path.basename(os.path.dirname(os.path.dirname(path)))[4:])
        with open(path) as f:
            rows.setdefault((ngpu, strategy), []).append(json.load(f))
    return rows


def mean_std(xs):
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", action="append",
                   help="default: results/e2e/vllm")
    args = p.parse_args()
    roots = args.root or ["/pscratch/sd/x/xuanyu/moe_imbalance/results/e2e/vllm"]

    rows, src = {}, {}
    for i, root in enumerate(roots):
        for key, runs in load(root).items():
            rows[key], src[key] = runs, i
    order = {s: i for i, s in enumerate(STRATEGY_ORDER)}
    keys = sorted(rows, key=lambda k: (k[0], order.get(k[1], 99), k[1]))
    print(f"{'ngpu':>4} {'strategy':<10} {'runs':>4} {'out tok/s':>16} "
          f"{'cv%':>5} {'total tok/s':>12} {'ttft p50':>9} {'tpot p50':>9} "
          f"{'headroom':>8} {'src':>3}")
    for ngpu, strategy in keys:
        runs = rows[(ngpu, strategy)]
        out_m, out_s = mean_std([r["output_throughput"] for r in runs])
        tot_m, _ = mean_std([r["total_token_throughput"] for r in runs])
        ttft = st.mean(r["median_ttft_ms"] for r in runs)
        tpot = st.mean(r["median_tpot_ms"] for r in runs)
        bal = rows.get((ngpu, "balanced"))
        head = (st.mean(r["output_throughput"] for r in bal) / out_m
                if bal else float("nan"))
        print(f"{ngpu:>4} {strategy:<10} {len(runs):>4} "
              f"{out_m:>9.0f} ±{out_s:>5.0f} {100 * out_s / out_m:>5.1f} "
              f"{tot_m:>12.0f} {ttft:>8.0f}m {tpot:>8.1f}m {head:>8.3f} "
              f"{src[(ngpu, strategy)]:>3}")


if __name__ == "__main__":
    main()
