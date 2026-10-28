#!/bin/bash
# Run a command on the first node of an existing (interactive) allocation as
# if it were that job's batch script, so nested srun can use every node.
#   slurm/in_alloc.sh <jobid> <command> [args...]
# A plain `srun --jobid` step inherits a one-node nodelist and SLURM_NTASKS=1,
# which makes nested multi-node sruns fail or silently shrink to one node.
JOB=$1; shift
FIRST=$(scontrol show hostnames "$(squeue -j "$JOB" -h -o %N)" | head -1)
exec srun --jobid="$JOB" --overlap -N1 -n1 -w "$FIRST" bash -c '
  NL=$(scontrol show job "$SLURM_JOB_ID" | grep -oP "^\s+NodeList=\K\S+")
  NN=$(scontrol show job "$SLURM_JOB_ID" | grep -oP "\bNumNodes=\K\d+")
  export SLURM_NODELIST=$NL SLURM_JOB_NODELIST=$NL SLURM_NNODES=$NN \
         SLURM_JOB_NUM_NODES=$NN
  unset SLURM_NTASKS SLURM_NPROCS SLURM_STEP_NUM_NODES SLURM_STEP_NODELIST \
        SLURM_TASKS_PER_NODE SLURM_STEP_NUM_TASKS
  exec "$@"' _ "$@"
