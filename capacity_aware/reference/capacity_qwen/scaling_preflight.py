"""Verify actual CUDA/NCCL topology before timed inference; save rank inventory."""
from collections import Counter
from datetime import timedelta
import json
import os
from pathlib import Path
import platform
import sys

import torch
import torch.distributed as dist


def validate_inventory(records, nodes, per_node):
    if len(records) != nodes * per_node:
        raise ValueError("World size differs from requested topology")
    hosts = Counter(r["hostname"] for r in records)
    if len(hosts) != nodes or set(hosts.values()) != {per_node}:
        raise ValueError(f"Unexpected ranks per host: {hosts}")
    if len({(r["hostname"], r["local_rank"]) for r in records}) != len(records):
        raise ValueError("Duplicate local rank on a host")
    for row in records:
        if row["visible_gpus"] < per_node or not 0 <= row["local_rank"] < per_node:
            raise ValueError("Not enough visible GPUs or invalid local rank")
    if len({(r["torch"], r["cuda"]) for r in records}) != 1:
        raise ValueError("Node environments disagree")


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        row = {"rank": dist.get_rank(), "local_rank": local,
               "hostname": platform.node(), "visible_gpus": torch.cuda.device_count(),
               "gpu": torch.cuda.get_device_name(local),
               "memory_bytes": torch.cuda.get_device_properties(local).total_memory,
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "slurm_node_id": os.environ.get("SLURM_NODEID")}
        records = [None] * dist.get_world_size()
        dist.all_gather_object(records, row)
        validate_inventory(records, int(os.environ["SCALING_NODES"]), int(os.environ["GPUS_PER_NODE"]))
        probe = torch.tensor([dist.get_rank() + 1.0], device="cuda")
        dist.all_reduce(probe)
        assert probe.item() == len(records) * (len(records) + 1) / 2
        if dist.get_rank() == 0:
            Path(sys.argv[1]).write_text(json.dumps({"status": "passed", "ranks": records}, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
