"""Four-rank all-to-all PROTOCOL SIMULATION, not a Gloo/NCCL backend test.

Each rank runs the actual EP forward in a thread. Only all_to_all_single is
replaced by a deterministic in-memory exchange which validates split sizes.
This remains useful on Windows wheels without a working Gloo transport.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import math
import threading

import torch

from capacity_qwen import expert_parallel
from capacity_qwen.ep_selftest import _tiny_block
from capacity_qwen.routing import build_plan, execute_plan


class _CollectiveSimulator:
    def __init__(self, world):
        self.world = world
        self.local = threading.local()
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(world, timeout=30)
        self.rounds = {}
        self.errors = {}

    def rank(self, group=None):
        return self.local.rank

    def all_to_all_single(self, output, input, output_split_sizes=None, input_split_sizes=None, group=None):
        rank, step = self.local.rank, self.local.step
        if input_split_sizes is None:
            assert input.shape[0] % self.world == 0
            input_split_sizes = [input.shape[0] // self.world] * self.world
        if output_split_sizes is None:
            assert output.shape[0] % self.world == 0
            output_split_sizes = [output.shape[0] // self.world] * self.world
        assert len(input_split_sizes) == len(output_split_sizes) == self.world
        assert sum(input_split_sizes) == input.shape[0]
        assert sum(output_split_sizes) == output.shape[0]
        with self.lock:
            self.rounds.setdefault(step, {})[rank] = (input.detach().clone(), output, input_split_sizes, output_split_sizes)
        leader = self.barrier.wait()
        if leader == 0:
            try:
                participants = self.rounds[step]
                assert set(participants) == set(range(self.world))
                for destination in range(self.world):
                    _, destination_buffer, _, received_sizes = participants[destination]
                    received_offset = 0
                    for source in range(self.world):
                        source_buffer, _, sent_sizes, _ = participants[source]
                        count = sent_sizes[destination]
                        assert count == received_sizes[source], (source, destination, sent_sizes, received_sizes)
                        sent_offset = sum(sent_sizes[:destination])
                        assert source_buffer.dtype == destination_buffer.dtype
                        assert source_buffer.shape[1:] == destination_buffer.shape[1:]
                        destination_buffer[received_offset:received_offset + count].copy_(
                            source_buffer[sent_offset:sent_offset + count])
                        received_offset += count
            except BaseException as exc:
                self.errors[step] = exc
        self.barrier.wait()
        if step in self.errors:
            raise self.errors[step]
        self.local.step += 1


def test_four_rank_protocol_simulation_matches_oracle(monkeypatch):
    world = 4
    simulator = _CollectiveSimulator(world)
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", simulator.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", simulator.all_to_all_single)
    # Make every rank's weights identical without racing global RNG state.
    full_blocks = [_tiny_block(world, torch.device("cpu"), torch.float32) for _ in range(world)]

    def worker(rank):
        simulator.local.rank, simulator.local.step = rank, 0
        full = full_blocks[rank]
        owned = expert_parallel.shard_expert_ids(8, rank, world)
        ep = expert_parallel.ExpertParallelMoE(copy.deepcopy(full.gate),
            {i: copy.deepcopy(full.experts[i]) for i in owned}, 8, 2, rank, world)
        ep.capture = True
        generator = torch.Generator().manual_seed(1000 + rank)
        hidden = torch.randn(1, 12 + rank * 3, 32, generator=generator)
        cases = [("baseline", math.inf, "qwen", hidden), ("baseline", math.inf, "paper", hidden),
                 ("td", math.inf, "qwen", hidden), ("td", 0, "qwen", hidden),
                 ("td", 1, "qwen", hidden), ("td", 1, "paper", hidden),
                 ("ed", 0, "qwen", hidden), ("ed", 1, "qwen", hidden),
                 ("ed", 1, "paper", hidden), ("ed", 8, "qwen", hidden),
                 ("ed", 1, "qwen", hidden[:, :0] if rank == 0 else hidden),
                 ("ed", 1, "qwen", hidden[:, :0])]
        outputs = []
        for method, gamma, normalization, x in cases:
            ep.set_policy(method, gamma, normalization)
            with torch.no_grad():
                logits = full.gate(x.reshape(-1, 32))
                plan = build_plan(logits, 2, method, gamma, normalization, local_experts=owned)
                expected = execute_plan(full, x, plan)
                actual, actual_logits = ep(x)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
            torch.testing.assert_close(actual_logits, logits, atol=0, rtol=0)
            record = ep.records[-1]
            assert record["added_remote_routes"] == 0
            assert record["send_routes_by_rank"][rank] == record["recv_routes_by_rank"][rank] == 0
            if method == "ed":
                remote = [i for i in range(8) if i not in owned]
                td = build_plan(logits, 2, "td", gamma, normalization, local_experts=owned)
                assert torch.equal(plan.kept_mask[:, remote], td.kept_mask[:, remote])
            outputs.append((record, plan.kept_mask.sum(0).tolist()))
        # Positive local work with zero remote traffic, independent of gamma=0.
        with torch.no_grad():
            full.gate.weight.zero_()
            for expert_id in range(8):
                full.gate.weight[expert_id, expert_id // 2] = 3 + .25 * (expert_id % 2)
            ep.gate.load_state_dict(full.gate.state_dict())
            local_input = torch.zeros(1, 8, 32)
            local_input[:, :, rank] = 1
            ep.set_policy("baseline", math.inf, "qwen")
            expected, _ = full(local_input)
            actual, _ = ep(local_input)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
        assert ep.records[-1]["local_routes"] == 16
        assert ep.records[-1]["remote_send_routes"] == ep.records[-1]["remote_recv_routes"] == 0
        return outputs

    with ThreadPoolExecutor(max_workers=world) as pool:
        futures = [pool.submit(worker, rank) for rank in range(world)]
        results = [future.result(timeout=90) for future in futures]
    assert len(simulator.rounds) == 13 * 4
    for case_index in range(12):
        planned_loads = [sum(results[rank][case_index][1][expert] for rank in range(world)) for expert in range(8)]
        total_capacity = sum(results[rank][case_index][0]["capacity"] or 0 for rank in range(world))
        for rank in range(world):
            record = results[rank][case_index][0]
            assert record["executed_expert_loads"] == planned_loads[rank * 2:rank * 2 + 2]
            assert record["recv_routes_by_rank"] == [results[source][case_index][0]["send_routes_by_rank"][rank] for source in range(world)]
            if record["capacity"] is not None:
                assert max(planned_loads) <= total_capacity
