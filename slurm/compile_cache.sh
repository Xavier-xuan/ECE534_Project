#!/bin/bash
# Keep the node-local compile caches (/tmp/$USER/moe_cache: Triton, Inductor,
# vLLM torch.compile, SGLang JIT; see env.sh) across jobs, so a fresh node
# does not recompile everything: restore on every node of the allocation at
# the start, save node 0's copy at the end. Caches are content-addressed, so
# after a code change only the changed kernels recompile.
#   slurm/compile_cache.sh restore|save      (inside an allocation)
set -uo pipefail
PROJ=/pscratch/sd/x/xuanyu/moe_imbalance
TAR=$PROJ/cache/compile_cache.tar
CACHE=/tmp/$USER/moe_cache
NNODES=${SLURM_JOB_NUM_NODES:-$(scontrol show job "$SLURM_JOB_ID" | grep -oP '\bNumNodes=\K\d+')}
case ${1:?restore or save} in
  restore)
    if [ ! -f "$TAR" ]; then echo "compile cache: none saved yet"; exit 0; fi
    srun -N "$NNODES" -n "$NNODES" --ntasks-per-node=1 --overlap \
      bash -c "mkdir -p $CACHE && tar -xf $TAR -C $CACHE" \
      && echo "compile cache: restored $(du -h "$TAR" | cut -f1) on $NNODES node(s)" ;;
  save)
    mkdir -p "$(dirname "$TAR")"
    # per-job temp name: concurrent jobs must not write the same file
    tar -cf "$TAR.tmp.$SLURM_JOB_ID" -C "$CACHE" . && mv "$TAR.tmp.$SLURM_JOB_ID" "$TAR" \
      && echo "compile cache: saved $(du -h "$TAR" | cut -f1)" ;;
esac
exit 0
