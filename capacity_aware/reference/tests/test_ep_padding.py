"""Padding never counts toward MoE capacity or expert execution.

The threaded four-rank case checks collective protocol and numerical results,
not NCCL performance. Full-model attention/scoring tests live in the evaluator.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import math

import pytest
import torch

from capacity_qwen import expert_parallel
from capacity_qwen.ep_loading import active_moe_tokens
from capacity_qwen.ep_selftest import _tiny_block
from capacity_qwen.routing import build_plan, execute_plan


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_ep(full, rank=0, world=1):
    owned = expert_parallel.shard_expert_ids(8, rank, world)
    return expert_parallel.ExpertParallelMoE(
        copy.deepcopy(full.gate), {i: copy.deepcopy(full.experts[i]) for i in owned},
        8, 2, rank, world,
    )


@pytest.mark.parametrize("method", ["baseline", "td", "ed"])
def test_mixed_lengths_route_only_real_tokens_and_scatter_back(method):
    full = _tiny_block(4, torch.device("cpu"), torch.float32)
    ep = make_ep(full)
    ep.set_policy(method, 1.0, "qwen")
    ep.capture = True
    generator = torch.Generator().manual_seed(419)
    hidden = torch.randn(2, 6, 32, generator=generator)
    mask = torch.tensor([[0, 0, 0, 0, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=torch.bool)
    active = mask.flatten().nonzero().flatten()
    # Padding values have large magnitude and must not compete with real tokens.
    hidden[~mask] = 1000
    compact = hidden.reshape(-1, 32).index_select(0, active)[None, :]
    with torch.no_grad():
        logits = full.gate(compact.reshape(-1, 32))
        plan = build_plan(logits, 2, method, 1.0, "qwen", local_experts=range(8))
        expected = execute_plan(full, compact, plan).reshape(-1, 32)
    gate_sizes = []
    handle = ep.gate.register_forward_pre_hook(lambda module, args: gate_sizes.append(args[0].shape[0]))
    try:
        with active_moe_tokens(ep, active):
            actual, actual_logits = ep(hidden)
    finally:
        handle.remove()
    assert gate_sizes == [7]
    assert actual.shape == hidden.shape
    assert actual_logits.shape == (12, 8)
    torch.testing.assert_close(actual.reshape(-1, 32).index_select(0, active), expected)
    torch.testing.assert_close(actual_logits.index_select(0, active), logits)
    assert torch.count_nonzero(actual[~mask]) == 0
    assert torch.count_nonzero(actual_logits[~mask.flatten()]) == 0
    record = ep.records[-1]
    assert record["num_tokens"] == 7
    assert record["num_input_slots"] == 12
    assert record["num_padding_tokens"] == 5
    assert record["original_topk_routes"] == 14
    assert record["capacity"] == (None if method == "baseline" else 1)
    assert ep.active_token_indices is None and ep.active_token_extent is None


@pytest.mark.parametrize("method", ["baseline", "td", "ed"])
def test_no_real_tokens_has_zero_output_and_capacity(method):
    ep = make_ep(_tiny_block(4, torch.device("cpu"), torch.float32))
    ep.set_policy(method, 1.0)
    ep.capture = True
    with active_moe_tokens(ep, torch.empty(0, dtype=torch.long)):
        output, logits = ep(torch.randn(1, 3, 32))
    assert output.shape == (1, 3, 32) and logits.shape == (3, 8)
    assert torch.count_nonzero(output) == torch.count_nonzero(logits) == 0
    record = ep.records[-1]
    assert record["num_tokens"] == record["original_topk_routes"] == record["kept_routes"] == 0
    assert record["num_padding_tokens"] == 3
    assert record["capacity"] == (None if method == "baseline" else 0)


def test_context_is_nested_and_restores_all_layers_after_exception():
    full = _tiny_block(4, torch.device("cpu"), torch.float32)
    model = torch.nn.ModuleList([make_ep(full), make_ep(full)])
    outer = torch.tensor([2, 5], dtype=torch.long)
    inner = torch.tensor([1, 3, 4], dtype=torch.long)
    with active_moe_tokens(model, outer):
        assert all(m.active_token_indices is outer for m in model)
        with active_moe_tokens(model, None):
            assert all(m.active_token_indices is None for m in model)
        assert all(m.active_token_indices is outer for m in model)
        with pytest.raises(RuntimeError, match="abort"):
            with active_moe_tokens(model, inner):
                assert all(m.active_token_indices is inner for m in model)
                raise RuntimeError("abort")
        assert all(m.active_token_indices is outer and m.active_token_extent == 6 for m in model)
    assert all(m.active_token_indices is None and m.active_token_extent is None for m in model)


@pytest.mark.parametrize("indices", [
    [1, 2], torch.tensor([[1, 2]]), torch.tensor([1., 2.]),
    torch.tensor([-1, 2]), torch.tensor([2, 2]), torch.tensor([2, 1]),
])
def test_invalid_active_indices_fail_before_installation(indices):
    ep = make_ep(_tiny_block(4, torch.device("cpu"), torch.float32))
    with pytest.raises(ValueError, match="active token indices"):
        with active_moe_tokens(ep, indices):
            pytest.fail("invalid context should not enter")
    assert ep.active_token_indices is None


def test_indices_beyond_input_fail_without_device_indexing():
    ep = make_ep(_tiny_block(4, torch.device("cpu"), torch.float32))
    with pytest.raises(ValueError, match="exceed"):
        with active_moe_tokens(ep, torch.tensor([0, 6])):
            ep(torch.zeros(1, 6, 32))
    assert ep.active_token_indices is None


def test_four_rank_padding_and_empty_source_match_compact_capacity_oracle(monkeypatch):
    from test_ep_protocol import _CollectiveSimulator
    world = 4
    simulator = _CollectiveSimulator(world)
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", simulator.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", simulator.all_to_all_single)
    full_blocks = [_tiny_block(world, torch.device("cpu"), torch.float32) for _ in range(world)]
    # Rank zero has no input tokens, but owns both hot original top-2 experts.
    # It therefore has to execute and return peer traffic for all three methods.
    for full in full_blocks:
        with torch.no_grad():
            full.gate.weight.zero_()
            full.gate.weight[0, 0] = 3
            full.gate.weight[1, 0] = 2

    def worker(rank):
        simulator.local.rank, simulator.local.step = rank, 0
        full = full_blocks[rank]
        ep = make_ep(full, rank, world)
        ep.capture = True
        generator = torch.Generator().manual_seed(7600 + rank)
        hidden = torch.randn(2, 9, 32, generator=generator)
        hidden[:, :, 0] = 1
        mask = torch.zeros((2, 9), dtype=torch.bool)
        if rank:
            mask[0, -(3 + rank):] = True
            mask[1, -(4 + rank):] = True
        active = mask.flatten().nonzero().flatten()
        owned = expert_parallel.shard_expert_ids(8, rank, world)
        records = []
        for method in ("baseline", "td", "ed"):
            ep.set_policy(method, 1.0, "qwen")
            compact = hidden.reshape(-1, 32).index_select(0, active)[None, :]
            with torch.no_grad():
                logits = full.gate(compact.reshape(-1, 32))
                plan = build_plan(logits, 2, method, 1.0, "qwen", local_experts=owned)
                expected = execute_plan(full, compact, plan).reshape(-1, 32)
            with active_moe_tokens(ep, active):
                actual, padded_logits = ep(hidden)
            torch.testing.assert_close(actual.reshape(-1, 32).index_select(0, active), expected, atol=2e-6, rtol=3e-5)
            torch.testing.assert_close(padded_logits.index_select(0, active), logits)
            assert torch.count_nonzero(actual[~mask]) == 0
            record = ep.records[-1]
            assert record["num_tokens"] == active.numel()
            assert record["num_padding_tokens"] == 18 - active.numel()
            assert record["capacity"] == (None if method == "baseline" else math.floor(active.numel() * 2 / 8))
            assert record["added_remote_routes"] == 0
            records.append(record)
        return records

    with ThreadPoolExecutor(max_workers=world) as pool:
        results = list(pool.map(worker, range(world)))
    assert len(simulator.rounds) == 3 * 4
    for policy in range(3):
        receiver = results[0][policy]
        assert receiver["num_tokens"] == receiver["remote_send_routes"] == 0
        assert receiver["remote_recv_routes"] > 0
        assert sum(receiver["executed_expert_loads"]) == receiver["remote_recv_routes"]
        assert sum(results[r][policy]["remote_send_routes"] for r in range(world)) == sum(
            results[r][policy]["remote_recv_routes"] for r in range(world))
