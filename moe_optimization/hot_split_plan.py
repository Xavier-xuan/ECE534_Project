"""Which experts to split across the EP group (P2), per MoE layer.

Greedy on recorded expert loads: repeatedly take the most loaded EP rank's
hottest expert and spread its work over all P ranks (each computes 1/P of the
intermediate dimension); keep the prefix with the lowest max rank load. A split slot
costs every rank SPLIT_COST_PER_RANK of a regular slot: 1/P of the FLOPs plus
the input/output row traffic, which splitting does not divide.

Usage (plan from a stats run's expert counts):
  python -m moe_optimization.hot_split_plan \
      results/e2e/vllm/ngpu16/zipf_1.0/expert_counts_rank0.npz \
      --ep-size 16 --out configs/hot_split/ngpu16_zipf_1.0.json
"""

import argparse
import json
import os

import numpy as np

# Row traffic of a split slot relative to a full one, from arithmetic
# intensity on A100 (EP16: ~5.7 ns vs ~84 ns per row); refine with
# bench/check_moe_optimization.py --optimization hot_split.
ROW_TRAFFIC_COST = 0.01


def expert_owner(num_experts: int, ep_size: int) -> np.ndarray:
    """vLLM linear placement (expert_map_manager.determine_expert_map)."""
    base, rem = divmod(num_experts, ep_size)
    owner = np.empty(num_experts, dtype=np.int64)
    start = 0
    for r in range(ep_size):
        n = base + (1 if r < rem else 0)
        owner[start:start + n] = r
        start += n
    return owner


def plan_layer(counts: np.ndarray, ep_size: int, max_hot: int) -> list[int]:
    owner = expert_owner(len(counts), ep_size)
    load = np.bincount(owner, weights=counts, minlength=ep_size).astype(float)
    split_cost = 1.0 / ep_size + ROW_TRAFFIC_COST
    hot: list[int] = []
    best, best_max = [], load.max()
    # Splitting one of several near-equal ranks' experts can raise the others
    # past the old max for a step, so run to max_hot and keep the best prefix.
    while len(hot) < max_hot:
        r = int(load.argmax())
        mine = [e for e in np.argsort(-counts) if owner[e] == r and e not in hot]
        if not mine or counts[mine[0]] == 0:
            break
        e = int(mine[0])
        load = load + counts[e] * split_cost
        load[r] -= counts[e]
        hot = hot + [e]
        if load.max() < best_max * 0.99:
            best, best_max = list(hot), load.max()
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("counts", help="expert_counts_rank0.npz from a stats run")
    p.add_argument("--ep-size", type=int, required=True)
    p.add_argument("--max-hot", type=int, default=16)
    p.add_argument("--min-tokens", type=int, default=4096,
                   help="only steps this large (prefill) shape the plan")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data = np.load(args.counts)
    counts = data["counts"].astype(np.int64)  # [steps, layers, experts]
    tokens = counts.sum(axis=2)[:, 0] // 8
    counts = counts[tokens >= args.min_tokens].sum(axis=0)
    layers = {}
    for layer, c in enumerate(counts):
        layers[str(layer)] = plan_layer(c.astype(float), args.ep_size,
                                        args.max_hot)
        owner = expert_owner(len(c), args.ep_size)
        before = np.bincount(owner, weights=c, minlength=args.ep_size)
        hot = layers[str(layer)]
        after = before.astype(float).copy()
        for e in hot:
            after[owner[e]] -= c[e]
            after += c[e] * (1.0 / args.ep_size + ROW_TRAFFIC_COST)
        print(f"layer {layer:>2}: hot={hot} max/mean "
              f"{before.max() / before.mean():.2f} -> "
              f"{after.max() / after.mean():.2f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"ep_size": args.ep_size, "num_experts": int(counts.shape[1]),
                   "source": os.path.abspath(args.counts), "hot": layers},
                  f, indent=1)


if __name__ == "__main__":
    main()
