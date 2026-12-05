"""Read a real tiny safetensors checkpoint while keeping only owned experts."""
import json
import re

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from capacity_qwen.ep_loading import ep_modules, load_model


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(23)
    config = Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=8, num_experts_per_tok=2, norm_topk_prob=True,
        tie_word_embeddings=False, use_cache=False,
    )
    config._attn_implementation = "sdpa"
    original = Qwen3MoeForCausalLM(config).eval()
    tensors = {name: tensor.detach().clone().contiguous() for name, tensor in original.state_dict().items()}
    snapshot = tmp_path / "checkpoint"
    snapshot.mkdir()
    config.save_pretrained(snapshot)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(snapshot / shard))
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
                    "weight_map": {name: shard for name in tensors}}), encoding="utf-8")
    return snapshot, original, tensors


@pytest.mark.parametrize("scope", ["layer", "full"])
@pytest.mark.parametrize("rank", [0, 3])
def test_loader_materializes_only_owned_experts(checkpoint, scope, rank):
    snapshot, original, tensors = checkpoint
    model, config, info = load_model(scope, snapshot, rank, 4, torch.device("cpu"), torch.float32)
    owned = {rank * 2, rank * 2 + 1}
    assert info["owned_expert_ids"] == sorted(owned)
    assert info["loaded_parameter_count_per_rank"] == sum(p.numel() for p in model.parameters())
    assert info["loaded_parameter_bytes_per_rank"] == sum(p.numel() * p.element_size() for p in model.parameters())
    assert info["pretrained"] is True
    assert len(ep_modules(model)) == (1 if scope == "layer" else 2)
    for _, module in ep_modules(model):
        assert set(module.experts.keys()) == {str(i) for i in owned}
    for name, parameter in model.named_parameters():
        assert not parameter.is_meta
        assert parameter.device.type == "cpu"
        assert parameter.dtype == torch.float32
        torch.testing.assert_close(parameter, tensors[name], atol=0, rtol=0)
        match = re.search(r"\.experts\.(\d+)\.", name)
        if match:
            assert int(match.group(1)) in owned
    assert all(not value.is_meta for value in model.buffers())
    assert sum(p.numel() for p in model.parameters()) < sum(p.numel() for p in original.parameters())


def test_full_loader_world_one_matches_original_forward(checkpoint):
    snapshot, original, _ = checkpoint
    model, _, _ = load_model("full", snapshot, 0, 1, torch.device("cpu"), torch.float32)
    ids = torch.tensor([[2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]])
    with torch.inference_mode():
        expected = original(ids, use_cache=False).logits
        actual = model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)


def test_first_layer_loader_prepares_true_causal_mlp_input(checkpoint):
    snapshot, original, _ = checkpoint
    model, _, _ = load_model("layer", snapshot, 0, 1, torch.device("cpu"), torch.float32)
    ids = torch.tensor([[2, 5, 7, 11, 13, 17, 19, 23]])
    inputs = []
    hook = original.model.layers[0].mlp.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach().clone()))
    try:
        with torch.inference_mode():
            original(ids, use_cache=False)
            prepared = model.prepare(ids)
            expected = original.model.layers[0].mlp(inputs[0])[0]
            actual = model(prepared)
    finally:
        hook.remove()
    torch.testing.assert_close(prepared, inputs[0], atol=2e-6, rtol=3e-5)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)


def test_missing_required_checkpoint_tensor_is_rejected(checkpoint):
    snapshot, _, _ = checkpoint
    path = snapshot / "model.safetensors.index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    del index["weight_map"]["model.layers.0.mlp.gate.weight"]
    path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks required tensors"):
        load_model("full", snapshot, 0, 4, torch.device("cpu"), torch.float32)


def test_bf16_loading_preserves_rotary_frequencies_in_fp32(checkpoint):
    snapshot, original, _ = checkpoint
    model, _, _ = load_model("full", snapshot, 0, 4, torch.device("cpu"), torch.bfloat16)
    assert all(parameter.dtype == torch.bfloat16 for parameter in model.parameters())
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, original.model.rotary_emb.inv_freq, atol=0, rtol=0)
