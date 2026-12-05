"""One Slurm task per node; each task starts local GPU workers with torchrun."""
import os
import sys


def command(env, args, executable=sys.executable):
    nodes = int(env["SCALING_NODES"])
    local = int(env["GPUS_PER_NODE"])
    node_rank = int(env["SLURM_PROCID"])
    if nodes < 1 or local < 1 or not 0 <= node_rank < nodes:
        raise ValueError("Invalid node topology")
    return [executable, "-m", "torch.distributed.run", "--nnodes", str(nodes),
            "--nproc-per-node", str(local), "--node-rank", str(node_rank),
            "--master-addr", env["MASTER_ADDR"], "--master-port", env["MASTER_PORT"],
            "--max-restarts", "0", *args]


if __name__ == "__main__":
    cmd = command(os.environ, sys.argv[1:])
    print("node launcher:", cmd, flush=True)
    os.execv(sys.executable, cmd)
