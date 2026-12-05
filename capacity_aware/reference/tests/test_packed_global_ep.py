"""The two floating-point exchanges must implement the same routes as legacy Global ED."""
import copy
from concurrent.futures import ThreadPoolExecutor
import math

import pytest
import torch

from capacity_qwen import expert_parallel
from capacity_qwen.ep_loading import packed_source_counts
from capacity_qwen.ep_selftest import _tiny_block
from capacity_qwen.routing import build_plan, execute_plan
from test_ep_protocol import _CollectiveSimulator


@pytest.mark.parametrize("tied_gate", [False, True])
def test_packed_ragged_round_trip_and_legacy_route_equivalence(monkeypatch, tied_gate):
    world = 4
    sim = _CollectiveSimulator(world)
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", sim.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", sim.all_to_all_single)
    full = _tiny_block(world, torch.device("cpu"), torch.float32)
    if tied_gate:
        # Equal scores for distinct tokens, so changing top-C tie handling is observable.
        with torch.no_grad():
            full.gate.weight.zero_()
    # Change splits on the same module, including a real source whose cap floors to zero.
    cases = [(1.0, [19, 12, 7, 0]), (1.0, [1, 20, 0, 14]), (8.0, [6, 5, 8, 2])]

    def worker(rank):
        sim.local.rank, sim.local.step = rank, 0
        owned = expert_parallel.shard_expert_ids(8, rank, world)
        block = expert_parallel.ExpertParallelMoE(copy.deepcopy(full.gate),
            {i: copy.deepcopy(full.experts[i]) for i in owned}, 8, 2, rank, world)
        gen = torch.Generator().manual_seed(150 + rank)
        for gamma, counts in cases:
            x = torch.randn(1, counts[rank], 32, generator=gen)
            with torch.no_grad():
                scores = full.gate(x.reshape(-1, 32))
                reference = build_plan(scores, 2, "ed_global", gamma, "qwen", owned)
                expected = execute_plan(full, x, reference)

            block.set_policy("ed_global", gamma)
            legacy, legacy_logits = block(x)
            start = sim.local.step
            block.set_policy("ed_global_packed", gamma)
            with packed_source_counts(block, counts):
                actual, logits = block(x)
            assert sim.local.step == start + 2
            torch.testing.assert_close(logits, legacy_logits, atol=0, rtol=0)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
            torch.testing.assert_close(actual, legacy, atol=2e-6, rtol=3e-5)

            caps = [min(n, math.floor(gamma * n * 2 / 8)) for n in counts]
            expected_send = [0 if peer == rank else 2 * caps[rank] for peer in range(world)]
            expected_receive = [0 if peer == rank else 2 * caps[peer] for peer in range(world)]
            outbound, _, sent, received = sim.rounds[start][rank]
            returned, _, back_sent, back_received = sim.rounds[start + 1][rank]
            assert list(sent) == list(back_received) == expected_send
            assert list(received) == list(back_sent) == expected_receive
            assert outbound.is_floating_point() and returned.is_floating_point()

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=world) as pool:
            list(pool.map(worker, range(world)))
    finally:
        torch.set_num_threads(previous)
    assert len(sim.rounds) == len(cases) * (4 + 2)
