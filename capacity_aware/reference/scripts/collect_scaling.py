#!/usr/bin/env python3
"""Collect only completed, pretrained runs; preserve topology and workload columns."""
import argparse
import csv
import json
from pathlib import Path


def rows(root):
    for path in sorted(root.glob("*/openbookqa.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        meta = report["metadata"]
        if not meta.get("completed") or not meta.get("pretrained"):
            print("Skipping incomplete/synthetic run:", path)
            continue
        config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
        topology = json.loads(path.with_name("topology.json").read_text(encoding="utf-8"))
        hosts = {r["hostname"] for r in topology["ranks"]}
        world = meta["world_size"]
        if world != config["world_size"] or world != len(topology["ranks"]):
            raise ValueError(f"Topology mismatch: {path}")
        baseline = next(r for r in report["results"] if r["method"] == "baseline")
        baseline_ms = sum(baseline["timing"]["critical_batch_ms"])
        for result in report["results"]:
            predictions = result["predictions"]
            total_ms = sum(result["timing"]["critical_batch_ms"])
            yield dict(run=path.parent.name, job_id=config["settings"]["SLURM_JOB_ID"],
                       nodes=len(hosts), total_gpus=world, gpus_per_node=world // len(hosts),
                       split=config["settings"]["SPLIT"], questions=len(predictions),
                       batch_per_rank=meta["batch_size_per_rank"], global_batch=meta["batch_size_per_rank"] * world,
                       scaling_mode=config["scaling_mode"], method=result["method"], gamma=result["gamma"],
                       accuracy=sum(p["correct"] for p in predictions) / len(predictions),
                       total_ms=total_ms, questions_per_second=len(predictions) * 1000 / total_ms,
                       speedup_vs_same_run_baseline=baseline_ms / total_ms,
                       peak_gpu_memory_gib=result["peak_memory_allocated_gib"], source=str(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, default=Path("scaling_summary.csv"))
    args = p.parse_args()
    records = list(rows(args.root))
    if not records:
        p.error("No completed pretrained results found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} rows to {args.output}")


if __name__ == "__main__":
    main()
