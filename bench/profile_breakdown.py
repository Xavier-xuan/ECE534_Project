"""Per-step GPU time breakdown per DP rank from vLLM torch-profiler traces.

vLLM annotates every engine step on the GPU timeline as
`execute_context_<n>(<ctx tokens>)_generation_<m>(<m>)`. Steps with context
tokens are prefill (chunk) steps, the others decode. With async scheduling
consecutive decode annotations overlap, so kernels are attributed to the step
type of the latest annotation and the number of real steps is taken from the
fused_moe launches (2 GEMMs per MoE layer). Reported per step: GPU time of
each kernel bucket and their sum (busy).
Across ranks: fused_moe max/mean is the expert-compute imbalance; with
all-gather / reduce-scatter dispatch, NCCL time above the fastest rank is
mostly waiting for the slowest rank (straggler wait).
"""

import argparse
import bisect
import glob
import gzip
import json
import os
import re
from collections import defaultdict

BUCKETS = [  # first match wins
    ("nccl", r"nccl"),
    ("fused_moe", r"fused_moe_kernel"),
    ("moe_glue", r"moe_align|moe_sum|topk|count_and_sort|silu_and_mul|"
                 r"act_and_mul|moe_permute|moe_unpermute"),
    ("attention", r"flash|attn|attention|fmha|paged|merge_attn|rotary|rope"),
    ("dense_gemm", r"gemm|cutlass|xmma|cublas|matmul"),
]
NAMES = [b for b, _ in BUCKETS] + ["other"]
STEP = re.compile(r"execute_context_\d+\((\d+)\)_generation_\d+\((\d+)\)")


def bucket(name: str) -> str:
    n = name.lower()
    for b, pat in BUCKETS:
        if re.search(pat, n):
            return b
    return "other"


def rank_stats(path: str, moe_layers: int) -> dict:
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    steps = sorted(((e["ts"], e["ts"] + e["dur"],
                     "prefill" if int(m.group(1)) > 0 else "decode")
                    for e in events if e.get("cat") == "gpu_user_annotation"
                    and (m := STEP.match(e["name"]))), key=lambda s: s[0])
    starts = [s[0] for s in steps]
    out = {t: {"steps": 0, "moe_launches": 0, **{n: 0.0 for n in NAMES}}
           for t in ("prefill", "decode")}
    for e in events:
        if e.get("cat") != "kernel" or "dur" not in e:
            continue
        i = bisect.bisect_right(starts, e["ts"]) - 1
        if i < 0 or e["ts"] >= steps[i][1]:
            continue
        t = out[steps[i][2]]
        b = bucket(e["name"])
        t[b] += e["dur"] / 1e3
        t["moe_launches"] += b == "fused_moe"
    for t in out.values():  # per-step averages
        t["steps"] = t["moe_launches"] / (2 * moe_layers)
        for k in NAMES:
            t[k] /= max(t["steps"], 1e-9)
        t["busy"] = sum(t[k] for k in NAMES)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace_dir")
    p.add_argument("--moe-layers", type=int, default=48)
    p.add_argument("--json", help="write the per-rank table here")
    args = p.parse_args()

    ranks = {}
    for path in glob.glob(os.path.join(args.trace_dir, "*.pt.trace.json.gz")):
        dp = int(re.search(r"dp(\d+)_", os.path.basename(path)).group(1))
        ranks[dp] = rank_stats(path, args.moe_layers)

    for t in ("prefill", "decode"):
        print(f"== {t} steps (ms per step)")
        print(f"{'rank':>4} {'steps':>6} {'busy':>7} " +
              " ".join(f"{n:>10}" for n in NAMES))
        for r in sorted(ranks):
            s = ranks[r][t]
            print(f"{r:>4} {s['steps']:>6.1f} {s['busy']:>7.2f} " +
                  " ".join(f"{s[n]:>10.2f}" for n in NAMES))
        moe = [ranks[r][t]["fused_moe"] for r in ranks]
        nccl = [ranks[r][t]["nccl"] for r in ranks]
        if moe and max(moe) > 0:
            print(f"fused_moe max/mean = {max(moe) / (sum(moe) / len(moe)):.3f};"
                  f" nccl above fastest rank = "
                  f"{[round(x - min(nccl), 2) for x in nccl]} ms")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(ranks, f, indent=1)


if __name__ == "__main__":
    main()
