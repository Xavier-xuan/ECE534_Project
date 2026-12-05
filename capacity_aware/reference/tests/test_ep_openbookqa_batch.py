"""Batched full-model QA semantics; these are not performance/quality claims."""
import copy
import math
import statistics

import pytest
import torch

from capacity_qwen import ep_openbookqa as evaluation
from capacity_qwen.ep_loading import ep_modules, replace_moe_blocks, set_policy
from capacity_qwen.openbookqa_report import summarize
from test_ep_chat import tiny_model
from test_ep_openbookqa import question


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("batch_size,expected_groups", [(1, 125), (16, 8), (64, 2), (128, 1)])
def test_all_500_questions_once_without_filling_tail_with_duplicates(batch_size, expected_groups):
    groups = math.ceil(500 / (4 * batch_size))
    assert groups == expected_groups
    indices = [evaluation.assigned_indices(g, r, 4, 500, batch_size) for g in range(groups) for r in range(4)]
    assert sorted(i for batch in indices for i in batch) == list(range(500))
    assert max(map(len, indices)) <= batch_size
    if batch_size == 64:
        assert list(map(len, indices)) == [64] * 4 + [61] * 4
    if batch_size == 128:
        assert list(map(len, indices)) == [125] * 4


def test_left_padding_and_position_ids_keep_all_real_questions_intact():
    tokenized = [[2, 3, 5], [7, 11, 13, 17, 19]]
    batch = evaluation.prepare_batch(tokenized, [0, 1], 0, torch.device("cpu"))
    assert batch["input_ids"].tolist() == [[0, 0, 2, 3, 5], [7, 11, 13, 17, 19]]
    assert batch["attention_mask"].tolist() == [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]
    assert batch["position_ids"].tolist() == [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]]
    assert batch["active_indices"].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]
    assert evaluation.batch_workload(tokenized, [0, 1], 2) == {
        "rank": 2, "indices": [0, 1], "real_questions": 2, "real_tokens": 8,
        "sequence_length": 5, "batch_rows": 2, "input_slots": 10, "padded_tokens": 2,
        "service_only": False,
    }


def test_batched_baseline_matches_individual_full_network_scores_and_excludes_padding():
    native = tiny_model()
    model = copy.deepcopy(native)
    replace_moe_blocks(model, 0, 1)
    tokenized = [[2, 5, 7, 11], [13, 17, 19, 23, 29, 31, 37], [41, 43, 47, 53, 59]]
    labels = [2, 3, 5, 7]
    batch = evaluation.prepare_batch(tokenized, [0, 1, 2], 0, torch.device("cpu"))
    set_policy(model, "baseline", 1.0, "qwen", capture=True)
    actual = evaluation.score_batch(model, batch, labels)
    expected = [evaluation.score_one(native, torch.tensor([ids]), labels) for ids in tokenized]
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(torch.tensor(a["label_logits"]), torch.tensor(b["label_logits"]), atol=3e-6, rtol=3e-5)
        assert a["predicted_label"] == b["predicted_label"]
    for _, module in ep_modules(model):
        assert module.records[-1]["num_tokens"] == 16
        assert module.records[-1]["num_padding_tokens"] == 5
        assert module.records[-1]["original_topk_routes"] == 16 * 2
        assert module.active_token_indices is None
    # Padding tokens must affect neither attention nor source MoE competition.
    altered = {**batch, "input_ids": batch["input_ids"].clone()}
    altered["input_ids"][batch["attention_mask"] == 0] = 61
    again = evaluation.score_batch(model, altered, labels)
    for a, b in zip(actual, again, strict=True):
        torch.testing.assert_close(torch.tensor(a["label_logits"]), torch.tensor(b["label_logits"]), atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("method", ["baseline", "td", "ed"])
def test_empty_source_is_not_a_replayed_question(method):
    model = tiny_model()
    replace_moe_blocks(model, 0, 1)
    set_policy(model, method, 1.0, "qwen", capture=True)
    batch = evaluation.prepare_batch([[3, 4, 5]], [], 0, torch.device("cpu"))
    assert batch["active_indices"].numel() == 0
    assert evaluation.score_batch(model, batch, [2, 3, 5, 7]) == []
    for _, module in ep_modules(model):
        record = module.records[-1]
        assert record["num_tokens"] == record["kept_routes"] == record["original_topk_routes"] == 0


def test_repeat_timing_reduces_ranks_before_repeats():
    per_rank = []
    for rank, repeats in enumerate(([100., 1., 1.], [1., 100., 1.], [1., 1., 100.])):
        per_rank.append({"predictions": [{"id": f"q{rank}", "index": rank}],
                         "batch_ms": [statistics.median(repeats)], "batch_repeat_ms": [repeats],
                         "peak_memory_allocated_gib": 0.0})
    result = evaluation.assemble_result("baseline", None, per_rank, 3, batch_size_per_rank=2, timing_repeats=3)
    assert result["timing"]["critical_repeat_ms"] == [[100., 100., 100.]]
    assert result["timing"]["critical_batch_ms"] == [100.]
    assert max(r[0] for r in result["timing"]["per_rank_batch_ms"]) == 1.


def test_repeated_batched_smoke_scores_each_question_once_and_report_validates(tmp_path, monkeypatch):
    rows = [question(i) for i in range(11)]
    metadata = {"name": "OpenBookQA", "split": "validation", "revision": "fixture",
                "sha256": "fixture-sha256", "num_examples": 11, "full_split_size": 11}
    monkeypatch.setattr(evaluation, "load_dataset", lambda *args: (copy.deepcopy(rows), dict(metadata)))
    args = evaluation.parser().parse_args([
        "--smoke", "--device", "cpu", "--expected-world-size", "1", "--split", "validation",
        "--batch-size-per-rank", "4", "--timing-repeats", "3", "--warmup", "1", "--methods", "td", "ed",
        "--gammas", "1.0", "--output", str(tmp_path / "batch.json"),
    ])
    report = evaluation.run(args, 0, 1, torch.device("cpu"))
    assert report["metadata"]["completed"] is True
    assert report["metadata"]["batch_size_per_rank"] == 4
    assert report["metadata"]["moe_padding_excluded"] is True
    assert len(report["metadata"]["batch_workloads"]) == 3
    for result in report["results"]:
        assert [p["index"] for p in result["predictions"]] == list(range(11))
        assert len(result["predictions"]) == 11
        assert len(result["timing"]["critical_batch_ms"]) == 3
        assert len(result["timing"]["critical_repeat_ms"][0]) == 3
    summary = summarize(report)
    assert all(r["num_questions"] == 11 for r in summary["comparisons"])
