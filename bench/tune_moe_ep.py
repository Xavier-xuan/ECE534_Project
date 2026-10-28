"""EP-aware tuning of vLLM's Triton fused_moe configs.

vLLM's benchmarks/kernels/benchmark_moe.py --enable-expert-parallel routes
all M tokens to the local experts. In DP+EP serving with all-gather dispatch
a rank gets M gathered tokens whose top-k ids span all 128 experts, and only
~1/EP of the (token, slot) pairs are local; the runtime looks the config up
by that M. This tuner benchmarks exactly that call: fused_experts with the
rank's expert_map and uniform routing over the global experts.

Search space and BLOCK_M pruning follow benchmark_moe.py. Work is split by
config across processes (one per GPU), then merged:
  python tune_moe_ep.py run   --local-experts 32 --shard 0 --num-shards 4 ...
  python tune_moe_ep.py merge --local-experts 32 --out-dir configs/fused_moe
"""

import argparse
import gc
import glob
import json
import os
import sys

import torch
import triton
from triton.testing import do_bench_cudagraph

GLOBAL_E, TOP_K, HIDDEN, INTER = 128, 8, 2048, 768
TOKENS = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024,
          1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768,
          49152, 65536]


def search_space() -> list[dict]:
    sys.path.insert(0, os.path.join(os.environ["PROJ"],
                                    "src/vllm/benchmarks/kernels"))
    from benchmark_moe import get_configs_compute_bound
    return get_configs_compute_bound(use_fp16=True, block_quant_shape=None)


def run(args):
    from vllm.model_executor.layers.fused_moe import (fused_experts,
                                                      override_config)
    torch.manual_seed(0)
    n_local = args.local_experts
    w1 = torch.randn(n_local, 2 * INTER, HIDDEN, device="cuda",
                     dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(n_local, HIDDEN, INTER, device="cuda",
                     dtype=torch.bfloat16) * 0.02
    emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32, device="cuda")
    emap[:n_local] = torch.arange(n_local, dtype=torch.int32, device="cuda")
    configs = search_space()[args.shard::args.num_shards]

    # Results are saved after every M so a crash loses at most one size, and
    # a rerun resumes. The GPU name is stored for the config file name.
    path = f"{args.work_dir}/E{n_local}_shard{args.shard}.json"
    saved = json.load(open(path)) if os.path.exists(path) else {}
    best = {int(m): v for m, v in saved.get("best", {}).items()}
    device = torch.cuda.get_device_name()
    for m in args.tokens:
        if m in best:
            continue
        x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
        ids = torch.rand(m, GLOBAL_E, device="cuda").topk(TOP_K).indices
        ids = ids.to(torch.int32)
        w = torch.full((m, TOP_K), 1.0 / TOP_K, device="cuda")
        rows = (m * TOP_K + GLOBAL_E - 1) // GLOBAL_E  # per expert, balanced
        max_bm = max(16, triton.next_power_of_2(rows))
        for cfg in configs:
            if cfg["BLOCK_SIZE_M"] > max_bm:
                continue

            def fn():
                fused_experts(x, w1, w2, w, ids, global_num_experts=GLOBAL_E,
                              expert_map=emap)

            try:
                with override_config(cfg):
                    fn()
                    us = do_bench_cudagraph(fn, rep=20) * 1e3
            except Exception as e:  # e.g. out of shared memory for a tile
                print(f"shard {args.shard} M={m} {cfg} failed: "
                      f"{type(e).__name__}: {str(e)[:100]}", flush=True)
                continue
            finally:
                # Captured graphs keep their memory pool alive; at large M
                # this exhausts the GPU after a few hundred configs.
                gc.collect()
                torch.cuda.empty_cache()
            if m not in best or us < best[m][0]:
                best[m] = (us, cfg)
        if m in best:
            print(f"shard {args.shard} E={n_local} M={m}: {best[m][0]:.1f} us "
                  f"{best[m][1]}", flush=True)
        with open(path, "w") as f:
            json.dump({"device": device,
                       "best": {str(k): v for k, v in best.items()}}, f)


def merge(args):
    best, devices = {}, set()
    for path in glob.glob(f"{args.work_dir}/E{args.local_experts}_shard*.json"):
        with open(path) as f:
            shard = json.load(f)
        devices.add(shard["device"])
        for m, (us, cfg) in shard["best"].items():
            if m not in best or us < best[m][0]:
                best[m] = (us, cfg)
    assert len(devices) == 1, devices
    out = {m: best[m][1] for m in sorted(best, key=int)}
    out["triton_version"] = triton.__version__
    os.makedirs(args.out_dir, exist_ok=True)
    # Same naming as vllm fused_moe.get_config_file_name (bf16: no dtype).
    device = devices.pop().replace(" ", "_")
    path = os.path.join(args.out_dir, f"E={args.local_experts},N={INTER},"
                                      f"device_name={device}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    for m in sorted(best, key=int):
        print(f"  M={m:>6}: {best[m][0]:9.1f} us  {best[m][1]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "merge"])
    p.add_argument("--local-experts", type=int, required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=TOKENS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--work-dir", default=os.path.join(
        os.environ.get("PROJ", "."), "results/tune_moe"))
    p.add_argument("--out-dir", default=os.path.join(
        os.environ.get("PROJ", "."), "configs/fused_moe"))
    args = p.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    run(args) if args.cmd == "run" else merge(args)


if __name__ == "__main__":
    main()
