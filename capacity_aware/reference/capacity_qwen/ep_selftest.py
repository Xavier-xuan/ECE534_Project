"""Distributed EP correctness preflight, using only a tiny random Qwen3 MoE.

Examples (run within a GPU allocation for CUDA):
  torchrun --standalone --nproc-per-node=4 -m capacity_qwen.ep_selftest --device cpu
  torchrun --standalone --nproc-per-node=4 -m capacity_qwen.ep_selftest --device cuda

This validates dispatch/combine and local-only ED expansion, not model quality.
No checkpoint is downloaded. CPU uses Gloo; CUDA uses NCCL and BF16.
"""
from __future__ import annotations

import argparse
import copy
from datetime import timedelta
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .expert_parallel import ExpertParallelMoE, PackedLayout, shard_expert_ids
from .routing import build_plan, execute_plan


def _tiny_block(world_size, device, dtype):
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    torch.manual_seed(731)
    config = Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=world_size * 2, num_experts_per_tok=2, norm_topk_prob=True,
    )
    return Qwen3MoeSparseMoeBlock(config).to(device=device, dtype=dtype).eval()


@torch.no_grad()
def run_distributed_checks(device):
    """Run after init_process_group; all ranks must call this in the same order."""
    device = torch.device(device)
    rank, world = dist.get_rank(), dist.get_world_size()
    if world > 32:
        raise ValueError("Tiny selftest supports at most 32 ranks")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    atol, rtol = (2e-3, 3e-2) if dtype == torch.bfloat16 else (2e-6, 3e-5)
    full = _tiny_block(world, device, dtype)
    owned = shard_expert_ids(len(full.experts), rank, world)
    ep = ExpertParallelMoE(copy.deepcopy(full.gate),
                          {i: copy.deepcopy(full.experts[i]) for i in owned},
                          len(full.experts), full.top_k, rank, world).to(device).eval()
    ep.capture = True
    # Distinct source inputs, including uneven token counts. The model weights
    # stay identical on every rank so the local full-expert oracle is valid.
    generator = torch.Generator(device="cpu").manual_seed(1000 + rank)
    hidden = torch.randn(1, 12 + rank * 3, 32, generator=generator).to(device=device, dtype=dtype)
    empty = hidden[:, :0]
    cases = [
        ("native_baseline", "baseline", math.inf, "qwen", hidden),
        ("paper_baseline", "baseline", math.inf, "paper", hidden),
        ("td_uncapped", "td", math.inf, "qwen", hidden),
        ("td_zero_capacity", "td", 0.0, "qwen", hidden),
        ("td_capped", "td", 1.0, "qwen", hidden),
        ("td_paper", "td", 1.0, "paper", hidden),
        ("ed_zero_capacity", "ed", 0.0, "qwen", hidden),
        ("ed_capped", "ed", 1.0, "qwen", hidden),
        ("ed_paper", "ed", 1.0, "paper", hidden),
        ("ed_large_capacity", "ed", float(len(full.experts)), "qwen", hidden),
        ("empty_source_rank0", "ed", 1.0, "qwen", empty if rank == 0 else hidden),
        ("all_empty_sources", "ed", 1.0, "qwen", empty),
        ("global_capped", "ed_global", 1.0, "qwen", hidden),
        ("budget_capped", "ed_budget", 1.0, "qwen", hidden),
        ("packed_capped", "ed_global_packed", 1.0, "qwen", hidden),
        ("packed_empty_source_rank0", "ed_global_packed", 1.0, "qwen", empty if rank == 0 else hidden),
        ("packed_all_empty", "ed_global_packed", 1.0, "qwen", empty),
    ]
    records = []

    def check_case(name, method, gamma, normalization, x):
        ep.set_policy(method, gamma, normalization)
        ep.records.clear()
        logits = full.gate(x.reshape(-1, x.shape[-1]))
        plan = build_plan(logits, full.top_k, method, gamma, normalization, local_experts=owned)
        oracle = execute_plan(full, x, plan)
        if method == "ed_global_packed":
            count = torch.tensor(x.shape[1], device=device, dtype=torch.int64)
            counts = [torch.empty_like(count) for _ in range(world)]
            dist.all_gather(counts, count)
            ep.packed_layout = PackedLayout.make([int(c.item()) for c in counts], ep)
        actual, actual_logits = ep(x)
        torch.testing.assert_close(actual_logits, logits, atol=0, rtol=0)
        torch.testing.assert_close(actual, oracle, atol=atol, rtol=rtol)
        assert actual.dtype == dtype and actual.shape == x.shape
        if method == "baseline" and normalization == "qwen" and x.numel():
            native, _ = full(x)
            torch.testing.assert_close(actual, native, atol=atol, rtol=rtol)
        assert len(ep.records) == 1
        captured = ep.records[0]
        if method not in {"ed_global", "ed_global_packed", "ed_budget"}:
            assert captured["added_remote_routes"] == 0
        assert captured["send_routes_by_rank"][rank] == 0
        assert captured["recv_routes_by_rank"][rank] == 0
        assert captured["kept_routes"] == captured["local_routes"] + captured["remote_send_routes"]
        assert sum(captured["send_routes_by_rank"]) == captured["remote_send_routes"]
        assert sum(captured["recv_routes_by_rank"]) == captured["remote_recv_routes"]

        # Physical destination execution must equal the sum of source plans;
        # this checks variable-sized dispatch as well as the returned outputs.
        global_loads = plan.kept_mask.sum(0).to(device=device, dtype=torch.int64)
        dist.all_reduce(global_loads, op=dist.ReduceOp.SUM)
        assert captured["executed_expert_loads"] == global_loads[list(owned)].cpu().tolist()
        send = torch.tensor(captured["send_routes_by_rank"], device=device, dtype=torch.int64)
        sends = [torch.empty_like(send) for _ in range(world)]
        dist.all_gather(sends, send)
        expected_receives = [int(source[rank].item()) for source in sends]
        assert captured["recv_routes_by_rank"] == expected_receives

        if plan.capacity is not None:
            assert torch.all(plan.kept_mask.sum(0) <= plan.capacity)
            cap_sum = torch.tensor(plan.capacity, device=device, dtype=torch.int64)
            dist.all_reduce(cap_sum, op=dist.ReduceOp.SUM)
            assert torch.all(global_loads <= cap_sum)
        if method == "ed":
            # New candidates are source-local. Remote retained routes must be
            # exactly the corresponding TD routes; ED creates no new traffic.
            local = torch.zeros(len(full.experts), dtype=torch.bool, device=device)
            local[list(owned)] = True
            added = plan.kept_mask & ~plan.original_mask
            assert not added[:, ~local].any()
            td = build_plan(logits, full.top_k, "td", gamma, normalization, local_experts=owned)
            assert torch.equal(plan.kept_mask[:, ~local], td.kept_mask[:, ~local])
        max_diff = (actual.float() - oracle.float()).abs().max().item() if actual.numel() else 0.0
        global_diff = torch.tensor(max_diff, device=device, dtype=torch.float64)
        dist.all_reduce(global_diff, op=dist.ReduceOp.MAX)
        records.append({"case": name, "method": method, "gamma": gamma if math.isfinite(gamma) else "inf",
                        "normalization": normalization, "max_abs_error_all_ranks": global_diff.item(),
                        "status": "passed"})

    for case in cases:
        check_case(*case)

    # Nonzero local work with zero remote routes on EVERY rank. This exercises
    # the empty all-to-all path independently of the all-dropped cases.
    full.gate.weight.zero_()
    for expert_id in range(len(full.experts)):
        full.gate.weight[expert_id, expert_id // 2] = 3.0 + (expert_id % 2) * 0.25
    ep.gate.load_state_dict(full.gate.state_dict())
    local_input = torch.zeros(1, 8, 32, device=device, dtype=dtype)
    local_input[:, :, rank] = 1
    check_case("nonempty_local_only", "baseline", math.inf, "qwen", local_input)
    assert ep.records[0]["local_routes"] == 16
    assert ep.records[0]["remote_send_routes"] == 0
    assert ep.records[0]["remote_recv_routes"] == 0

    return {"status": "passed", "world_size": world, "backend": dist.get_backend(),
            "device_type": device.type, "dtype": str(dtype), "cases": records,
            "atol": atol, "rtol": rtol, "pretrained": False,
            "scope": "Tiny random real Qwen3-MoE; distributed correctness, not quality or speedup"}


def spawn_gloo_worker(rank, world_size, init_method, output_path):
    """Multiprocessing entry point used by pytest; file store works on Windows."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=90))
    try:
        result = run_distributed_checks(torch.device("cpu"))
        if rank == 0:
            Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=Path("results/ep_selftest.json"))
    args = parser.parse_args(argv)
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    if args.device == "cuda":
        if not torch.cuda.is_available() or not dist.is_nccl_available():
            raise RuntimeError("CUDA selftest requires a CUDA/NCCL-enabled PyTorch build")
        # A Slurm task may see only its allocated device; torchrun sees all.
        index = 0 if torch.cuda.device_count() == 1 else local_rank
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    else:
        torch.set_num_threads(1)
        device = torch.device("cpu")
    if "RANK" not in os.environ and "SLURM_PROCID" in os.environ:
        os.environ["RANK"] = os.environ["SLURM_PROCID"]
        os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(seconds=120))
    try:
        result = run_distributed_checks(device)
        if dist.get_rank() == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"EP selftest passed: {len(result['cases'])} cases, {result['world_size']} ranks, {result['backend']}", flush=True)
            print(f"Saved: {args.output.resolve()}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
