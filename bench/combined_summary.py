"""Throughput and quality of every combined_sweep variant, per GPU count.

Reads results/combined/<variant>/vllm/ngpu<N>/natural/ (slurm/combined_sweep.sbatch):
run*.json (vllm bench serve), gsm8k.log, obqa.json. Prints mean output tok/s
over the timed runs, speedup over the vLLM baseline and over the kernel-only
variant of the same allocation, median TTFT / TPOT, and the two accuracies.
--markdown prints the same table as Markdown.
"""

import argparse
import glob
import json
import os
import re
import statistics as st

ORDER = ["vllm", "kernel", "kernel_cwh", "kernel_ged_g1.5", "combined_g1.5",
         "kernel_ged_g3", "combined_g3"]


def read(vdir):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{vdir}/run*.json"))]
    row = {}
    if runs:
        row["tput"] = st.mean(r["output_throughput"] for r in runs)
        row["ttft"] = st.mean(r["median_ttft_ms"] for r in runs)
        row["tpot"] = st.mean(r["median_tpot_ms"] for r in runs)
        row["runs"] = len(runs)
    try:
        m = re.search(r"(\d+)/(\d+) = ([\d.]+)", open(f"{vdir}/gsm8k.log").read())
        row["gsm8k"] = float(m.group(3)) * 100 if m else None
    except OSError:
        pass
    try:
        row["obqa"] = json.load(open(f"{vdir}/obqa.json"))["accuracy_pct"]
    except (OSError, KeyError, ValueError):
        pass
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/pscratch/sd/x/xuanyu/moe_imbalance/results/combined")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args()
    data = {}
    for vdir in glob.glob(f"{a.root}/*/vllm/ngpu*/natural"):
        v = vdir.split(os.sep)[-4]
        n = int(re.search(r"ngpu(\d+)", vdir).group(1))
        data[(v, n)] = read(vdir)
    variants = sorted({v for v, _ in data}, key=lambda v: (ORDER.index(v) if v in ORDER else 99, v))
    head = ["GPUs", "variant", "out tok/s", "vs vLLM", "vs kernel", "TTFT ms", "TPOT ms",
            "GSM8K %", "OBQA %"]
    rows = []
    for n in sorted({n for _, n in data}):
        base = data.get(("vllm", n), {}).get("tput")
        kern = data.get(("kernel", n), {}).get("tput")
        for v in variants:
            r = data.get((v, n))
            if r is None:
                continue
            t = r.get("tput")
            f = lambda x, fmt: "-" if x is None else format(x, fmt)  # noqa: E731
            rows.append([str(n), v, f(t, ".0f"),
                         f(t / base if t and base else None, ".3f"),
                         f(t / kern if t and kern else None, ".3f"),
                         f(r.get("ttft"), ".0f"), f(r.get("tpot"), ".1f"),
                         f(r.get("gsm8k"), ".1f"), f(r.get("obqa"), ".1f")])
    if a.markdown:
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join("---" if i < 2 else "---:" for i in range(len(head))) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(x) for x in col) for col in zip(head, *rows)]
        for r in [head] + rows:
            print("  ".join(x.rjust(k) if i > 1 else x.ljust(k) for i, (x, k) in enumerate(zip(r, w))))


if __name__ == "__main__":
    main()
