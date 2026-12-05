#!/usr/bin/env bash
set -Eeuo pipefail
: "${SCRATCH:?Set SCRATCH to the Perlmutter scratch directory}"
: "${SLURM_JOB_ID:?Run this script inside a four-GPU Slurm allocation}"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CWH_IMAGE=docker:vllm/vllm-openai:v0.13.0
export CWH_SAFE_DEADLINE="$(
    scontrol show job "$SLURM_JOB_ID" -o | python3 -c '
import re
import sys
import time

match = re.search(r"\bEndTime=([^ ]+)", sys.stdin.read())
if not match or match[1] in ("Unknown", "None"):
    raise SystemExit("Cannot determine the Slurm allocation end time.")
end = time.mktime(time.strptime(match[1], "%Y-%m-%dT%H:%M:%S"))
finish = int(end - 300)
if finish <= time.time() + 120:
    raise SystemExit("Insufficient allocation time.")
print(finish)
'
)"
srun -N 1 -n 1 -G 4 --gpu-bind=none     shifter --image="$CWH_IMAGE" --module=gpu     --volume="$SCRATCH:/work" --volume="$root:/cwh"     bash /cwh/run.sh run "$@"
