"""Actual disk-backed CUDA inference, using a tiny random genuine Qwen3-MoE.

This verifies the adapter/device-hook integration; it is not a pretrained-model
quality or full-checkpoint performance measurement.
"""
import pytest
import torch
from accelerate import disk_offload
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from capacity_qwen.adapter import CapacityController


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA disk-offload integration requires a GPU")
def test_real_disk_offload_materializes_weights_with_capacity_controller(tmp_path):
    torch.manual_seed(29)
    config = Qwen3MoeConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        moe_intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=8, num_experts_per_tok=2, max_position_embeddings=128,
        norm_topk_prob=True, use_cache=False,
    )
    config._attn_implementation = "sdpa"
    model = Qwen3MoeForCausalLM(config).to(device="cuda:0", dtype=torch.bfloat16).eval()
    ids = torch.randint(0, config.vocab_size, (1, 32), device="cuda:0")
    with torch.inference_mode():
        reference = model(ids, use_cache=False).logits.detach().clone()
    model.to("cpu")
    disk_offload(model, tmp_path / "weights", execution_device=torch.device("cuda:0"))
    assert all(parameter.device.type == "meta" for parameter in model.parameters())
    assert (tmp_path / "weights" / "index.json").is_file()
    moe_blocks = [module for module in model.modules() if module.__class__.__name__ == "Qwen3MoeSparseMoeBlock"]
    forward_attrs = ["_old_forward" if hasattr(module, "_old_forward") else "forward" for module in moe_blocks]
    original_forward = [getattr(module, attr) for module, attr in zip(moe_blocks, forward_attrs)]
    # disk_offload can hook only weight-bearing leaves, leaving the MoE
    # container itself unhooked. Preserve every real hook, whichever its level.
    hooked_modules = [module for module in model.modules() if hasattr(module, "_hf_hook")]
    hook_objects = [module._hf_hook for module in hooked_modules]
    assert len(hooked_modules) > 20

    controller = CapacityController("baseline", capture=False)
    assert controller.install(model) == 2
    try:
        assert all(module._hf_hook is hook for module, hook in zip(hooked_modules, hook_objects))
        with torch.inference_mode():
            baseline = model(ids, use_cache=False).logits
            torch.testing.assert_close(baseline, reference, atol=0, rtol=0)
            controller.set_policy("td", float("inf"))
            unlimited = model(ids, use_cache=False).logits
            torch.testing.assert_close(unlimited, reference, atol=2e-3, rtol=2e-2)
            assert not controller.records
            controller.capture = True
            controller.set_policy("td", 1.0)
            constrained = model(ids, use_cache=False).logits
            assert torch.isfinite(constrained).all()
            assert len(controller.records) == 2
            assert all(record["capacity"] == 8 and record["max_load"] <= 8 for record in controller.records)
            assert all(parameter.device.type == "meta" for parameter in model.parameters())
    finally:
        controller.remove()
    assert all(getattr(module, attr) == forward
               for module, attr, forward in zip(moe_blocks, forward_attrs, original_forward))
    with torch.inference_mode():
        restored = model(ids, use_cache=False).logits
    torch.testing.assert_close(restored, reference, atol=0, rtol=0)
    assert all(parameter.device.type == "meta" for parameter in model.parameters())
