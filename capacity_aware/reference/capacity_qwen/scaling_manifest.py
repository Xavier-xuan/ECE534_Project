"""Record reproducibility settings without dumping credentials or the environment."""
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    keys = "SCALING_NODES GPUS_PER_NODE SLURM_JOB_ID SLURM_JOB_NODELIST GLOBAL_BATCH_SIZE BATCH_SIZE_PER_RANK SPLIT LIMIT METHODS GAMMAS WARMUP TIMING_REPEATS PROFILE_PHASES PHASE_REPEATS SMOKE_ONLY MODEL_SNAPSHOT VENV_PATH PYTORCH_MODULE OPENBOOKQA_DIR".split()
    defaults = dict(GLOBAL_BATCH_SIZE="256", SPLIT="test", LIMIT="500",
                    METHODS="td ed ed_global ed_global_packed ed_budget", GAMMAS="0.75 1.0 1.25 1.5 2.0",
                    WARMUP="5", TIMING_REPEATS="5", PROFILE_PHASES="1", PHASE_REPEATS="3", SMOKE_ONLY="0")
    settings = {k: os.environ.get(k, defaults.get(k)) for k in keys}
    world = int(settings["SCALING_NODES"]) * int(settings["GPUS_PER_NODE"])
    batch = int(settings["BATCH_SIZE_PER_RANK"] or int(settings["GLOBAL_BATCH_SIZE"]) // world)
    files = [*Path("capacity_qwen").glob("*.py"), *Path("scripts").glob("*.sbatch"), *Path("scripts").glob("*.py")]
    result = {"settings": settings, "world_size": world, "batch_size_per_rank": batch,
              "global_batch_size": batch * world,
              "scaling_mode": "fixed_per_rank_batch" if settings["BATCH_SIZE_PER_RANK"] else "fixed_global_batch",
              "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
