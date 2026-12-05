"""Four-rank full-Qwen batching checked against source-capacity oracles.

Only collective transport is simulated. Each rank runs actual independent
masked attention and both tiny-Qwen MoE layers, including an empty source rank.
This is a correctness test, not a performance measurement or NCCL validation.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
from types import MethodType

import pytest
import torch

from capacity_qwen import ep_openbookqa as evaluation
from capacity_qwen import expert_parallel
from capacity_qwen.ep_loading import collect_records, ep_modules, packed_source_counts, replace_moe_blocks, set_policy
from capacity_qwen.routing import build_plan, execute_plan


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def full_oracle(model, batch, rank, method, labels):
    """Full unsharded model, but ED candidates/capacity follow this source.

    Flatten and compact each layer's real tokens before making any routing
    decision, run retained pairs through all original experts, then scatter
    back to the masked batch. Every batch member competes in the same source
    capacity pool while its attention remains isolated from other questions.
    """
    model = copy.deepcopy(model)
    owned = expert_parallel.shard_expert_ids(8, rank, 4)
    active = batch["attention_mask"].reshape(-1).nonzero(as_tuple=True)[0]
    captured = []

    def reference(block, hidden):
        flat = hidden.reshape(-1, hidden.shape[-1])
        compact = flat.index_select(0, active)
        logits = block.gate(compact)
        plan = build_plan(logits, block.top_k, method, 1.0, "qwen", local_experts=owned)
        computed = execute_plan(block, compact[None, :], plan).reshape_as(compact)
        result = torch.zeros_like(flat)
        result.index_copy_(0, active, computed)
        padded_logits = logits.new_zeros((flat.shape[0], 8))
        padded_logits.index_copy_(0, active, logits)
        captured.append({"capacity": plan.capacity, "tokens": active.numel(),
                         "loads": plan.kept_mask.sum(0).tolist()})
        return result.reshape_as(hidden), padded_logits

    for module in model.modules():
        if module.__class__.__name__ == "Qwen3MoeSparseMoeBlock":
            module.forward = MethodType(reference, module)
    with torch.no_grad():
        output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                       position_ids=batch["position_ids"], use_cache=False, logits_to_keep=1)
    return [evaluation.score_labels(output.logits[i:i + 1], labels)
            for i in range(batch["real_questions"])], captured


@pytest.mark.parametrize("method", ["baseline", "td", "ed", "ed_global", "ed_budget", "ed_global_packed"])
def test_four_rank_batched_full_model_matches_unsharded_compact_oracles(monkeypatch, method):
    from test_ep_chat import tiny_model
    from test_ep_protocol import _CollectiveSimulator

    full = tiny_model()
    tokenized = [((torch.arange(length) * (i + 2) + 3) % 63 + 1).tolist()
                 for i, length in enumerate([7, 13, 18, 9, 16, 11])]
    partitions = [[0, 1, 2], [3, 4], [5], []]
    batches = [evaluation.prepare_batch(tokenized, indices, 0, torch.device("cpu"))
               for indices in partitions]
    labels = [2, 3, 5, 7]
    oracle_method = "ed_global" if method == "ed_global_packed" else method
    reference = [full_oracle(full, batches[rank], rank, oracle_method, labels) for rank in range(4)]
    counts = [int(b["attention_mask"].sum()) for b in batches]
    models = [copy.deepcopy(full) for _ in range(4)]
    simulator = _CollectiveSimulator(4)
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", simulator.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", simulator.all_to_all_single)

    def worker(rank):
        simulator.local.rank, simulator.local.step = rank, 0
        model = models[rank]
        replace_moe_blocks(model, rank, 4)
        set_policy(model, method, 1.0, "qwen", capture=True)
        context = packed_source_counts(model, counts) if method == "ed_global_packed" else nullcontext()
        with context:
            result = evaluation.score_batch(model, batches[rank], labels)
        records = collect_records(model)
        assert all(m.active_token_indices is None and m.active_token_extent is None for _, m in ep_modules(model))
        return result, records

    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(worker, range(4)))
    collectives_per_layer = 2 if method == "ed_global_packed" else 4
    assert len(simulator.rounds) == 2 * collectives_per_layer
    assert actual[3][0] == []
    for rank, (scores, records) in enumerate(actual):
        expected_scores, expected_layers = reference[rank]
        assert len(scores) == len(partitions[rank])
        assert len(records) == len(expected_layers) == 2
        for found, expected in zip(scores, expected_scores, strict=True):
            assert found["predicted_label"] == expected["predicted_label"]
            assert found["unrestricted_argmax_token_id"] == expected["unrestricted_argmax_token_id"]
            torch.testing.assert_close(torch.tensor(found["label_logits"]),
                                       torch.tensor(expected["label_logits"]), atol=2e-6, rtol=3e-5)
            torch.testing.assert_close(torch.tensor(found["label_probs"]),
                                       torch.tensor(expected["label_probs"]), atol=2e-6, rtol=3e-5)
        real_tokens = sum(len(tokenized[i]) for i in partitions[rank])
        slots = batches[rank]["input_ids"].numel()
        for layer, (record, expected) in enumerate(zip(records, expected_layers, strict=True)):
            assert record["num_tokens"] == real_tokens == expected["tokens"]
            assert record["num_input_slots"] == slots
            assert record["num_padding_tokens"] == slots - real_tokens
            assert record["capacity"] == expected["capacity"] == (
                None if method == "baseline" else math.floor(real_tokens * 2 / 8))
            assert record["expert_loads"] == expected["loads"]
            if method not in {"ed_global", "ed_budget", "ed_global_packed"}:
                assert record["added_remote_routes"] == 0
            all_source_loads = [sum(reference[r][1][layer]["loads"][expert] for r in range(4))
                                for expert in range(8)]
            assert record["executed_expert_loads"] == all_source_loads[rank * 2:rank * 2 + 2]
    if method in {"ed_global", "ed_budget", "ed_global_packed"}:
        assert sum(rec["added_remote_routes"] for _, layers in actual for rec in layers) > 0
    # The empty source has no predictions or source routes, but must provide
    # expert service to peers instead of skipping the forward/collectives.
    assert all(record["num_tokens"] == record["remote_send_routes"] == 0 for record in actual[3][1])
    assert sum(record["remote_recv_routes"] for record in actual[3][1]) > 0
