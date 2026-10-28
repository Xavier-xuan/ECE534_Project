"""Expert/rank load statistics from routing_control recorder dumps.

Input: expert_counts_rank0.npz with counts [steps, layers, experts] (global
counts of each forward step, as seen after the DP all-gather).

Rank loads assume vLLM's linear expert placement (expert_map_manager.py
determine_expert_map): rank r owns a contiguous block, the first E % N ranks
get one extra expert.

Main metric, moe_inflation = sum_{step,layer} max_r L_r / sum mean_r L_r:
how much longer expert compute takes than with perfect balance, if each
layer's MoE time follows its busiest rank's token count.
"""

import argparse
import json

import numpy as np


def rank_of_expert(num_experts: int, ep_size: int) -> np.ndarray:
    base, rem = divmod(num_experts, ep_size)
    owner = np.empty(num_experts, dtype=np.int64)
    for r in range(ep_size):
        start = r * base + min(r, rem)
        owner[start:start + base + (1 if r < rem else 0)] = r
    return owner


def analyze(counts: np.ndarray, ep_size: int, top_k: int,
            decode_max_tokens: int) -> dict:
    steps, layers, experts = counts.shape
    counts = counts.astype(np.int64)
    owner = rank_of_expert(experts, ep_size)
    onehot = np.eye(ep_size, dtype=np.int64)[owner]          # [E, N]
    rank_load = counts @ onehot                                # [S, L, N]
    tokens = counts[:, 0, :].sum(-1) / top_k                   # [S]
    active = tokens > 0

    def inflation(mask):
        rl = rank_load[mask]
        mx, mean = rl.max(-1), rl.mean(-1)
        ok = mean > 0
        return {
            "steps": int(mask.sum()),
            "tokens": float(tokens[mask].sum()),
            "moe_inflation": float(mx[ok].sum() / mean[ok].sum()),
            "ir_mean": float((mx[ok] / mean[ok]).mean()),
            "ir_p99": float(np.percentile(mx[ok] / mean[ok], 99)),
        }

    decode = active & (tokens <= decode_max_tokens)
    prefill = active & (tokens > decode_max_tokens)
    out = {
        "steps": steps, "layers": layers, "experts": experts,
        "ep_size": ep_size,
        "all": inflation(active),
        "decode_like": inflation(decode) if decode.any() else None,
        "prefill_like": inflation(prefill) if prefill.any() else None,
    }

    # Expert-level skew over the whole run, per layer.
    per_layer = counts[active].sum(0)                          # [L, E]
    skew = per_layer.max(-1) / per_layer.mean(-1)
    out["expert_max_over_mean"] = {
        "mean_over_layers": float(skew.mean()),
        "max_over_layers": float(skew.max()),
        "per_layer": [round(float(x), 3) for x in skew],
    }

    # Decode is memory-bound: cost tracks how many distinct local experts
    # each rank has to load, not its token count.
    if decode.any():
        act = (counts[decode] > 0).astype(np.int64) @ onehot     # [S, L, N]
        out["decode_active_experts"] = {
            "mean_per_rank": float(act.mean()),
            "experts_per_rank": float(experts / ep_size),
            "max_over_mean": float((act.max(-1) / np.maximum(
                act.mean(-1), 1e-9)).mean()),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("--ep-size", type=int, required=True)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--decode-max-tokens", type=int, required=True,
                   help="steps with at most this many tokens count as decode "
                        "(use ngpu * max_num_seqs)")
    p.add_argument("--out", help="write the summary JSON here")
    args = p.parse_args()

    data = np.load(args.npz)
    res = analyze(data["counts"], args.ep_size, args.top_k,
                  args.decode_max_tokens)
    res["meta"] = json.loads(str(data["meta"]))
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    summary = {k: res[k] for k in ("all", "decode_like", "prefill_like")}
    print(json.dumps(summary, indent=1))
    print("expert max/mean (mean over layers):",
          round(res["expert_max_over_mean"]["mean_over_layers"], 3))


if __name__ == "__main__":
    main()
