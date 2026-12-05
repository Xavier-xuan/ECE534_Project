"""Answer-blind OpenBookQA classification and EP correctness checks.

Four-rank tests simulate collective transport; no NCCL performance is claimed.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from types import MethodType, SimpleNamespace

import pytest
import torch

from capacity_qwen import ep_openbookqa as evaluation
from capacity_qwen.ep_loading import replace_moe_blocks, set_policy


@pytest.fixture(autouse=True)
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def question(index=0):
    return {"id": f"q-{index}", "question": f"Which substance conducts electricity? {index}",
            "choices": [{"label": label, "text": text} for label, text in zip("ABCD", ("rubber", "copper", "plastic", "wood"))],
            "answer_key": "B"}


class InspectTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs))
        # Deterministic nonempty tokenization, without importing an HF tokenizer.
        return [ord(char) % 128 for char in messages[0]["content"]]

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(text)]

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_question_tokenization_is_blind_to_gold_and_auxiliary_facts():
    tokenizer = InspectTokenizer()
    config = SimpleNamespace(num_experts=128, num_experts_per_tok=8, max_position_embeddings=2048, vocab_size=128)
    row = question()
    original = evaluation.tokenize_question(row, tokenizer, config, [.5, 1], 1024)
    altered = {**row, "answer_key": "D", "fact1": "SECRET_FACT", "solution": "SECRET_SOLUTION"}
    assert evaluation.tokenize_question(altered, tokenizer, config, [.5, 1], 1024) == original
    altered.pop("answer_key")
    assert evaluation.tokenize_question(altered, tokenizer, config, [.5, 1], 1024) == original
    assert tokenizer.calls[0] == tokenizer.calls[1] == tokenizer.calls[2]
    messages, kwargs = tokenizer.calls[0]
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert "SECRET" not in messages[0]["content"]
    assert kwargs == {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}


def test_label_tokens_are_reversible_distinct_single_tokens():
    tokenizer = InspectTokenizer()
    assert evaluation.label_token_ids(tokenizer) == [65, 66, 67, 68]
    tokenizer.encode = lambda text, **kwargs: [ord(text), 0]
    with pytest.raises(ValueError, match="exactly one"):
        evaluation.label_token_ids(tokenizer)


def test_merged_or_nonreversible_label_tokens_are_rejected():
    tokenizer = InspectTokenizer()
    tokenizer.decode = lambda ids: " A"
    with pytest.raises(ValueError, match="reversible"):
        evaluation.label_token_ids(tokenizer)
    # A context-dependent toy decoder can pass reversibility while reusing IDs.
    tokenizer.encode = lambda label, **kwargs: setattr(tokenizer, "label", label) or [1]
    tokenizer.decode = lambda ids: tokenizer.label
    with pytest.raises(ValueError, match="distinct"):
        evaluation.label_token_ids(tokenizer)


def test_restricted_label_argmax_and_conditional_probabilities_are_stable():
    logits = torch.full((1, 1, 8), -10_000.0)
    logits[0, 0, 0] = 50_000  # The unconstrained model wants a non-label token.
    logits[0, 0, 2:6] = torch.tensor([10_000, 10_002, 9_998, 10_001])
    result = evaluation.score_labels(logits, [2, 3, 4, 5])
    assert result["predicted_label"] == "B"
    assert result["unrestricted_argmax_token_id"] == 0
    assert result["unrestricted_is_label"] is False
    assert sum(result["label_probs"]) == pytest.approx(1.0)
    torch.testing.assert_close(torch.tensor(result["label_probs"]), torch.softmax(torch.tensor([0., 2., -2., 1.]), 0))
    shifted = evaluation.score_labels(logits - 20_000, [2, 3, 4, 5])
    assert shifted["label_probs"] == result["label_probs"]


@pytest.mark.parametrize("labels", [[1, 1, 2, 3], [0, 1, 2], [-1, 1, 2, 3], [1, 2, 3, 8]])
def test_invalid_label_ids_are_rejected(labels):
    with pytest.raises(ValueError, match="four distinct"):
        evaluation.score_labels(torch.zeros(1, 1, 8), labels)


def test_nonfinite_logits_are_rejected_even_outside_candidate_labels():
    logits = torch.zeros(1, 1, 8)
    logits[0, 0, 7] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        evaluation.score_labels(logits, [1, 2, 3, 4])


def test_last_batch_service_only_rank_has_no_prediction_but_its_time_counts():
    per_rank = []
    for rank in range(4):
        records = []
        for group in range(2):
            index = evaluation.assigned_index(group, rank, 4, 5)
            if index is not None:
                records.append({"id": f"q-{index}", "index": index})
        per_rank.append({"predictions": records, "batch_ms": [10 + rank, 20 + rank * 10],
                         "peak_memory_allocated_gib": rank / 10})
    result = evaluation.assemble_result("ed", 1.0, per_rank, 5)
    assert [p["index"] for p in result["predictions"]] == list(range(5))
    assert result["timing"]["critical_batch_ms"] == [13, 50]
    assert result["timing"]["num_questions"] == 5
    assert result["peak_memory_allocated_gib"] == .3
    assert evaluation.assigned_index(1, 3, 4, 5) is None


def test_assemble_rejects_missing_or_duplicate_question_and_invalid_timing():
    rank = {"predictions": [{"id": "q-0", "index": 0}], "batch_ms": [1], "peak_memory_allocated_gib": 0}
    with pytest.raises(ValueError, match="exactly once"):
        evaluation.assemble_result("baseline", None, [rank], 2)
    corrupt = {**rank, "batch_ms": [float("nan")]}
    with pytest.raises(ValueError, match="finite and positive"):
        evaluation.assemble_result("baseline", None, [corrupt], 1)


def test_full_tiny_qwen_ep_one_matches_native_label_scores_and_uses_no_cache():
    from test_ep_chat import tiny_model
    original = tiny_model()
    model = copy.deepcopy(original)
    replace_moe_blocks(model, 0, 1)
    inputs = torch.tensor([[2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]])
    calls = []

    def inspect(module, args, kwargs):
        calls.append(kwargs)

    handle = model.register_forward_pre_hook(inspect, with_kwargs=True)
    try:
        actual = evaluation.score_one(model, inputs, [2, 3, 5, 7])
    finally:
        handle.remove()
    with torch.no_grad():
        expected = evaluation.score_labels(original(input_ids=inputs, use_cache=False, logits_to_keep=1).logits, [2, 3, 5, 7])
    assert actual["predicted_label"] == expected["predicted_label"]
    torch.testing.assert_close(torch.tensor(actual["label_logits"]), torch.tensor(expected["label_logits"]), atol=2e-6, rtol=3e-5)
    assert len(calls) == 1
    assert torch.equal(calls[0]["input_ids"], inputs)
    assert calls[0]["use_cache"] is False and calls[0]["logits_to_keep"] == 1
    assert "labels" not in calls[0]


def test_cpu_smoke_run_records_all_questions_without_claiming_quality(tmp_path, monkeypatch):
    rows = [question(i) for i in range(6)]
    metadata = {"name": "OpenBookQA", "split": "test", "revision": "fixture",
                "sha256": "fixture-sha256", "num_examples": 6, "full_split_size": 6}
    monkeypatch.setattr(evaluation, "load_dataset", lambda directory, split: (copy.deepcopy(rows), dict(metadata)))
    output = tmp_path / "results.json"
    args = evaluation.parser().parse_args(["--smoke", "--device", "cpu", "--expected-world-size", "1",
                                           "--limit", "5", "--gammas", "1.0", "--warmup", "0", "--output", str(output)])
    report = evaluation.run(args, 0, 1, torch.device("cpu"))
    assert report["metadata"]["completed"] is True
    assert report["metadata"]["pretrained"] is False
    assert report["metadata"]["protocol"] == evaluation.PROTOCOL
    assert report["metadata"]["dataset"]["subset"] is True
    assert report["metadata"]["dataset"]["num_examples"] == 5
    assert [r["method"] for r in report["results"]] == ["baseline", "ed"]
    for result in report["results"]:
        assert len(result["predictions"]) == 5
        assert len(result["timing"]["critical_batch_ms"]) == 5
        for prediction in result["predictions"]:
            assert prediction["correct"] == (prediction["predicted_label"] == prediction["answer_key"])
            assert prediction["prompt_tokens"] == 32
            assert sum(prediction["label_probs"]) == pytest.approx(1.0)
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert not output.with_name(output.name + ".partial").exists()


def test_four_rank_full_model_label_scores_match_independent_local_capacity_oracle(monkeypatch):
    from test_ep_chat import tiny_model
    from test_ep_protocol import _CollectiveSimulator
    from capacity_qwen import expert_parallel
    from capacity_qwen.routing import build_plan, execute_plan

    full = tiny_model()
    copies = [copy.deepcopy(full) for _ in range(4)]
    inputs = [(torch.arange(12 + rank)[None, :] + 3) % 64 for rank in range(4)]
    expected = []
    for rank in range(4):
        per_policy = []
        for method in ("baseline", "ed"):
            reference = copy.deepcopy(full)
            owned = expert_parallel.shard_expert_ids(8, rank, 4)

            def oracle(block, hidden, _method=method, _owned=owned):
                logits = block.gate(hidden.reshape(-1, hidden.shape[-1]))
                plan = build_plan(logits, block.top_k, _method, 1.0, "qwen", local_experts=_owned)
                return execute_plan(block, hidden, plan), logits

            for block in reference.modules():
                if block.__class__.__name__ == "Qwen3MoeSparseMoeBlock":
                    block.forward = MethodType(oracle, block)
            per_policy.append(evaluation.score_one(reference, inputs[rank], [2, 3, 5, 7]))
        expected.append(per_policy)
    simulator = _CollectiveSimulator(4)
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", simulator.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", simulator.all_to_all_single)

    def worker(rank):
        simulator.local.rank, simulator.local.step = rank, 0
        model = copies[rank]
        replace_moe_blocks(model, rank, 4)
        results = []
        for method in ("baseline", "ed"):
            set_policy(model, method, 1.0, "qwen")
            results.append(evaluation.score_one(model, inputs[rank], [2, 3, 5, 7]))
        return results

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))
    assert len(simulator.rounds) == 2 * 2 * 4  # policies * layers * collectives
    for rank in range(4):
        for policy in range(2):
            assert results[rank][policy]["predicted_label"] == expected[rank][policy]["predicted_label"]
            torch.testing.assert_close(torch.tensor(results[rank][policy]["label_logits"]),
                                       torch.tensor(expected[rank][policy]["label_logits"]), atol=2e-6, rtol=3e-5)
