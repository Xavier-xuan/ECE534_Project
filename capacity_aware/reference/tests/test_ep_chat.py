"""Generation semantics on real tiny Qwen plus controlled EOS coordination.

These are single-process correctness tests; they do not validate NCCL transport.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from capacity_qwen import ep_chat
from capacity_qwen.ep_loading import ep_modules, replace_moe_blocks


@pytest.fixture(autouse=True)
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_model():
    torch.manual_seed(77)
    config = Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        moe_intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=8, num_experts_per_tok=2, norm_topk_prob=True,
        tie_word_embeddings=False, use_cache=False,
        max_position_embeddings=128, eos_token_id=None, pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    return Qwen3MoeForCausalLM(config).eval()


def ep_model():
    model = tiny_model()
    replace_moe_blocks(model, rank=0, world_size=1)
    return model


def capture_forwards(model):
    calls = []

    def hook(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        cache = kwargs.get("past_key_values")
        calls.append({
            "length": ids.shape[1], "use_cache": kwargs.get("use_cache"),
            "cache_length": cache.get_seq_length() if cache is not None else None,
            "policies": [block.method for _, block in ep_modules(module)],
        })

    handle = model.register_forward_pre_hook(hook, with_kwargs=True)
    return calls, handle


@pytest.mark.parametrize("ed_mode", ["prefill", "recompute"])
def test_baseline_greedy_tokens_match_native_qwen_generate(ed_mode):
    original = tiny_model()
    model = copy.deepcopy(original)
    replace_moe_blocks(model, rank=0, world_size=1)
    ids = torch.tensor([[2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]])
    with torch.no_grad():
        expected = original.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=6, do_sample=False, use_cache=ed_mode == "prefill",
            eos_token_id=None, pad_token_id=0,
        )[0, ids.shape[1]:].tolist()
    actual = ep_chat.generate_one(model, ids, method="baseline", ed_mode=ed_mode,
                                  max_new_tokens=6, eos_token_ids=())
    assert actual["generated_token_ids"] == expected
    assert actual["generated_tokens"] == 6
    assert actual["finish_reason"] == "length"
    assert actual["synchronized_steps"] == 6
    assert actual["dummy_steps"] == 0
    assert len(actual["decode_ms_samples"]) == 5
    assert actual["e2e_ms"] >= actual["prefill_ms"] >= 0


def test_ed_prefill_switches_to_baseline_with_real_kv_cache():
    model = ep_model()
    ids = torch.tensor([[2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]])
    calls, handle = capture_forwards(model)
    try:
        result = ep_chat.generate_one(model, ids, method="ed", gamma=1.0,
                                     ed_mode="prefill", max_new_tokens=4)
    finally:
        handle.remove()
    assert result["generated_tokens"] == 4
    assert [call["length"] for call in calls] == [12, 1, 1, 1]
    assert [call["cache_length"] for call in calls] == [None, 12, 13, 14]
    assert all(call["use_cache"] is True for call in calls)
    assert calls[0]["policies"] == ["ed", "ed"]
    assert all(call["policies"] == ["baseline", "baseline"] for call in calls[1:])


def test_ed_recompute_replays_complete_available_prefix_without_cache():
    model = ep_model()
    ids = torch.tensor([[2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]])
    calls, handle = capture_forwards(model)
    try:
        result = ep_chat.generate_one(model, ids, method="ed", gamma=1.0,
                                     ed_mode="recompute", max_new_tokens=4)
    finally:
        handle.remove()
    assert result["generated_tokens"] == 4
    assert [call["length"] for call in calls] == [12, 13, 14, 15]
    assert all(call["cache_length"] is None for call in calls)
    assert all(call["use_cache"] is False for call in calls)
    assert all(call["policies"] == ["ed", "ed"] for call in calls)


class ForcedEOSModel(torch.nn.Module):
    """Always emits EOS, while the caller simulates a still-active other rank."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, use_cache, past_key_values=None, **kwargs):
        prior = past_key_values.length if past_key_values is not None else 0
        self.calls.append((input_ids.detach().clone(), use_cache, prior))
        logits = torch.zeros((1, 1, 8), device=input_ids.device)
        logits[..., 2] = 10
        cache = SimpleNamespace(length=prior + input_ids.shape[1]) if use_cache else None
        return SimpleNamespace(logits=logits, past_key_values=cache)


@pytest.mark.parametrize("ed_mode", ["prefill", "recompute"])
def test_finished_rank_still_services_forwards_without_extra_answer_tokens(ed_mode):
    model = ForcedEOSModel()
    local_states = []

    def any_active(local_active):
        local_states.append(bool(local_active))
        # The first local token is EOS; another rank needs two more steps.
        return len(local_states) < 3

    result = ep_chat.generate_one(model, torch.tensor([[3, 4, 5, 6]]),
                                 method="baseline", ed_mode=ed_mode,
                                 max_new_tokens=6, eos_token_ids=(2,), any_active=any_active)
    assert result["generated_token_ids"] == [2]
    assert result["generated_tokens"] == 1
    assert result["finish_reason"] == "eos"
    assert local_states == [False, False, False]
    assert len(model.calls) == result["synchronized_steps"] == 3
    assert result["dummy_steps"] == 2
    assert result["decode_ms_samples"] == []
    assert 0 <= result["answer_completion_ms"] <= result["e2e_ms"]
    if ed_mode == "prefill":
        assert [call[0].shape[1] for call in model.calls] == [4, 1, 1]
        assert [call[2] for call in model.calls] == [0, 4, 5]
    else:
        # At most the first accepted EOS is added. Dummy forwards must not
        # grow an unbounded context after the local request has completed.
        lengths = [call[0].shape[1] for call in model.calls]
        assert lengths[1] == lengths[2]
        assert lengths[1] in (4, 5)
        assert all(call[1] is False for call in model.calls)


def test_all_ranks_done_at_eos_avoids_an_unnecessary_forward():
    model = ForcedEOSModel()
    result = ep_chat.generate_one(model, torch.tensor([[3, 4, 5, 6]]),
                                 max_new_tokens=6, eos_token_ids=(2,),
                                 any_active=lambda active: active)
    assert len(model.calls) == result["synchronized_steps"] == 1
    assert result["generated_token_ids"] == [2]
    assert result["dummy_steps"] == 0


def test_generation_stops_exactly_at_token_limit_without_eos():
    model = ForcedEOSModel()
    states = []

    def any_active(active):
        states.append(bool(active))
        return active

    result = ep_chat.generate_one(model, torch.tensor([[3, 4, 5, 6]]),
                                 max_new_tokens=3, eos_token_ids=(), any_active=any_active)
    assert result["generated_token_ids"] == [2, 2, 2]
    assert states == [True, True, False]
    assert result["finish_reason"] == "length"
    assert result["synchronized_steps"] == 3


def test_prompt_validation_rejects_zero_capacity_and_context_overflow():
    config = SimpleNamespace(num_experts=128, num_experts_per_tok=8, max_position_embeddings=128)
    with pytest.raises(ValueError, match="capacity is zero"):
        ep_chat.validate_prompt_length(15, config, 1.0, 16, 64)
    assert ep_chat.validate_prompt_length(16, config, 1.0, 16, 64) == 1
    with pytest.raises(ValueError, match="context limit"):
        ep_chat.validate_prompt_length(64, config, 1.0, 65, 64)
    with pytest.raises(ValueError, match="No silent truncation"):
        ep_chat.validate_prompt_length(65, config, 1.0, 16, 64)


def test_chat_history_and_utf8_bom_are_preserved(tmp_path):
    rows = [{"id": "follow-up", "messages": [
        {"role": "system", "content": "回答要简洁。"},
        {"role": "user", "content": "什么是专家并行？"},
        {"role": "assistant", "content": "把专家分布在多张卡上。"},
        {"role": "user", "content": "它和数据并行的区别呢？"},
    ]}]
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8-sig")
    assert ep_chat.load_prompts(path) == rows


@pytest.mark.parametrize("rows, message", [
    ([{"id": "same", "messages": [{"role": "user", "content": "a"}]},
      {"id": "same", "messages": [{"role": "user", "content": "b"}]}], "ids must be unique"),
    ([{"id": "unfinished", "messages": [{"role": "assistant", "content": "hello"}]}], "last message"),
    ([{"id": "empty", "messages": [{"role": "user", "content": " "}]}], "nonempty text"),
])
def test_invalid_conversations_are_rejected_before_model_forward(tmp_path, rows, message):
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ep_chat.load_prompts(path)


def test_eos_ids_union_includes_generation_config_and_validates_vocab(tmp_path):
    config = SimpleNamespace(vocab_size=64, eos_token_id=[2, 3])
    tokenizer = SimpleNamespace(eos_token_id=3)
    path = tmp_path / "generation_config.json"
    path.write_text(json.dumps({"eos_token_id": [3, 7]}), encoding="utf-8")
    assert ep_chat.eos_ids(config, tokenizer, tmp_path) == [2, 3, 7]
    path.write_text(json.dumps({"eos_token_id": 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid EOS"):
        ep_chat.eos_ids(config, tokenizer, tmp_path)


def test_four_rank_cached_generation_protocol_with_early_eos(monkeypatch):
    """Real full-model forwards, simulated transport; this is NOT NCCL QA."""
    from test_ep_protocol import _CollectiveSimulator
    from capacity_qwen import expert_parallel

    world = 4
    full = tiny_model()
    copies = [copy.deepcopy(full) for _ in range(world)]
    inputs = [(torch.arange(12 + rank)[None, :] + 3) % 64 for rank in range(world)]
    with torch.no_grad():
        expected = [full.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=3, do_sample=False, use_cache=True,
                                 eos_token_id=None, pad_token_id=0)[0, ids.shape[1]:].tolist()
                    for ids in inputs]
    stop = expected[0][0]
    simulator = _CollectiveSimulator(world)
    active_flags = [True] * world
    active_barrier = threading.Barrier(world, timeout=30)
    monkeypatch.setattr(expert_parallel.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(expert_parallel.dist, "get_rank", simulator.rank)
    monkeypatch.setattr(expert_parallel.dist, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(expert_parallel.dist, "all_to_all_single", simulator.all_to_all_single)

    def worker(rank):
        simulator.local.rank, simulator.local.step = rank, 0
        model = copies[rank]
        replace_moe_blocks(model, rank, world)

        def active_check(local_active):
            active_flags[rank] = bool(local_active)
            active_barrier.wait()
            result = any(active_flags)
            active_barrier.wait()
            return result

        return ep_chat.generate_one(model, inputs[rank], method="baseline",
                                    max_new_tokens=3, eos_token_ids=(stop,) if rank == 0 else (),
                                    any_active=active_check)

    with ThreadPoolExecutor(max_workers=world) as pool:
        futures = [pool.submit(worker, rank) for rank in range(world)]
        results = [future.result(timeout=90) for future in futures]
    assert len(simulator.rounds) == 3 * 2 * 4  # steps * MoE layers * collectives
    assert results[0]["generated_token_ids"] == expected[0][:1]
    assert results[0]["dummy_steps"] == 2
    assert results[0]["finish_reason"] == "eos"
    for rank in range(1, world):
        assert results[rank]["generated_token_ids"] == expected[rank]
        assert results[rank]["dummy_steps"] == 0
        assert results[rank]["finish_reason"] == "length"
    assert all(result["synchronized_steps"] == 3 for result in results)
