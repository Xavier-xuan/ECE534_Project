"""Topology, launch and large-EP correctness. Simulated transport is not NCCL."""
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path

import pytest
import torch

from capacity_qwen import expert_parallel
from capacity_qwen.ep_loading import load_model, packed_source_counts
from capacity_qwen.ep_selftest import _tiny_block
from capacity_qwen.routing import build_plan, execute_plan
from capacity_qwen.scaling_launch import command
from capacity_qwen.scaling_preflight import validate_inventory
from test_ep_protocol import _CollectiveSimulator

spec = importlib.util.spec_from_file_location("submit_scaling", Path(__file__).parents[1] / "scripts/submit_scaling.py")
submit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submit)


@pytest.mark.parametrize("nodes,total,local", [(1, 4, 4), (2, 4, 2), (2, 8, 4), (4, 16, 4)])
def test_perlmutter_topology_and_launch(nodes, total, local):
    case = submit.topology(nodes, total)
    assert case["gpus_per_node"] == local
    sbatch = submit.sbatch_command(case, Path("/shared/project"), "account", "regular", "02:00:00", False)
    assert f"--ntasks={nodes}" in sbatch
    for node in range(nodes):
        env = dict(SCALING_NODES=str(nodes), GPUS_PER_NODE=str(local), SLURM_PROCID=str(node),
                   MASTER_ADDR="nid001", MASTER_PORT="23456")
        cmd = command(env, ["-m", "capacity_qwen.ep_selftest"], "/venv/bin/python")
        assert cmd[cmd.index("--node-rank") + 1] == str(node)
        assert cmd[cmd.index("--nproc-per-node") + 1] == str(local)
        assert "--standalone" not in cmd


@pytest.mark.parametrize("nodes,total", [(1, 8), (1, 16), (2, 16)])
def test_impossible_requests_fail(nodes, total):
    with pytest.raises(ValueError, match="Perlmutter has 4"):
        submit.topology(nodes, total)


def test_inventory_rejects_multiple_launchers_on_same_host():
    records = [dict(hostname=f"node{r // 2}", local_rank=r % 2, visible_gpus=2,
                    torch="2.8", cuda="12.9") for r in range(4)]
    validate_inventory(records, 2, 2)
    records[-1]["hostname"] = "node0"
    with pytest.raises(ValueError, match="ranks per host"):
        validate_inventory(records, 2, 2)


@pytest.mark.parametrize("world", [4, 8, 16, 32])
def test_smoke_loader_can_shard_on_larger_world(world):
    model, config, info = load_model("full", None, world - 1, world, torch.device("cpu"), torch.float32, smoke=True)
    assert config.num_experts % world == 0
    assert len(info["owned_expert_ids"]) == config.num_experts // world


@pytest.mark.parametrize("world", [4, 8, 16])
def test_scaling_protocol_matches_dense_oracle(monkeypatch, world):
    sim = _CollectiveSimulator(world)
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", sim.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", sim.all_to_all_single)
    full = _tiny_block(world, torch.device("cpu"), torch.float32)
    experts = len(full.experts)
    counts = [0 if r == 0 else world * 2 + r for r in range(world)]
    blocks = []
    for rank in range(world):
        sim.local.rank = rank
        owned = expert_parallel.shard_expert_ids(experts, rank, world)
        blocks.append(expert_parallel.ExpertParallelMoE(copy.deepcopy(full.gate),
            {i: copy.deepcopy(full.experts[i]) for i in owned}, experts, 2, rank, world))

    def worker(rank):
        sim.local.rank, sim.local.step = rank, 0
        block = blocks[rank]
        owned = expert_parallel.shard_expert_ids(experts, rank, world)
        x = torch.randn(1, counts[rank], 32, generator=torch.Generator().manual_seed(400 + rank))
        for method in ("baseline", "td", "ed", "ed_global", "ed_global_packed", "ed_budget"):
            block.set_policy(method, 1.0)
            with torch.inference_mode(), packed_source_counts(block, counts):
                logits = full.gate(x.reshape(-1, 32))
                plan = build_plan(logits, 2, method, 1.0, "qwen", local_experts=owned)
                expected = execute_plan(full, x, plan)
                actual, _ = block(x)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=world) as pool:
            list(pool.map(worker, range(world)))
    finally:
        torch.set_num_threads(previous)


def test_collector_excludes_smoke_and_incomplete_runs(tmp_path):
    import json
    collector_spec = importlib.util.spec_from_file_location("collect_scaling", Path(__file__).parents[1] / "scripts/collect_scaling.py")
    collector = importlib.util.module_from_spec(collector_spec)
    collector_spec.loader.exec_module(collector)
    for name, pretrained, completed in [("smoke", False, True), ("partial", True, False), ("real", True, True)]:
        folder = tmp_path / name
        folder.mkdir()
        report = {"metadata": dict(pretrained=pretrained, completed=completed, world_size=4, batch_size_per_rank=64),
                  "results": [{"method": method, "gamma": gamma, "predictions": [{"correct": True}, {"correct": False}],
                               "timing": {"critical_batch_ms": [ms]}, "peak_memory_allocated_gib": 20}
                              for method, gamma, ms in [("baseline", None, 100), ("ed", 1.0, 50)]]}
        (folder / "openbookqa.json").write_text(json.dumps(report))
        if name == "real":
            (folder / "config.json").write_text(json.dumps({"world_size": 4, "settings": {"SLURM_JOB_ID": "123", "SPLIT": "test"}, "scaling_mode": "fixed_global_batch"}))
            (folder / "topology.json").write_text(json.dumps({"ranks": [{"hostname": f"node{r // 2}"} for r in range(4)]}))
    rows = list(collector.rows(tmp_path))
    assert len(rows) == 2
    assert rows[1]["nodes"] == 2 and rows[1]["total_gpus"] == 4
    assert rows[1]["accuracy"] == 0.5
    assert rows[1]["speedup_vs_same_run_baseline"] == 2.0


@pytest.mark.parametrize("world", [4, 16])
def test_expanded_preflight_against_oracle_with_simulated_collectives(monkeypatch, world):
    from capacity_qwen import ep_selftest
    sim = _CollectiveSimulator(world)
    original = _tiny_block(world, torch.device("cpu"), torch.float32)
    monkeypatch.setattr(ep_selftest, "_tiny_block", lambda *args: copy.deepcopy(original))
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", sim.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(expert_parallel.dist, "get_backend", lambda: "simulated")
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", sim.all_to_all_single)

    def all_gather(outputs, value, **kwargs):
        flat = value.reshape(-1)
        received = flat.new_empty(world * flat.numel())
        sim.all_to_all_single(received, flat.repeat(world))
        for output, chunk in zip(outputs, received.reshape(world, -1), strict=True):
            output.copy_(chunk.reshape_as(output))

    def all_reduce(value, op=expert_parallel.dist.ReduceOp.SUM, **kwargs):
        copies = [torch.empty_like(value) for _ in range(world)]
        all_gather(copies, value)
        stacked = torch.stack(copies)
        value.copy_(stacked.max(0).values if op == expert_parallel.dist.ReduceOp.MAX else stacked.sum(0))

    monkeypatch.setattr(expert_parallel.dist, "all_gather", all_gather)
    monkeypatch.setattr(expert_parallel.dist, "all_reduce", all_reduce)

    def worker(rank):
        sim.local.rank, sim.local.step = rank, 0
        result = ep_selftest.run_distributed_checks("cpu")
        assert len(result["cases"]) == 18
        assert all(case["status"] == "passed" for case in result["cases"])

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=world) as pool:
            list(pool.map(worker, range(world)))
    finally:
        torch.set_num_threads(previous)
