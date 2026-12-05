import pytest
import torch
from accelerate.hooks import ModelHook, add_hook_to_module
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from capacity_qwen.adapter import CapacityController
from capacity_qwen.routing import build_plan, execute_plan


def config():
    return Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                          moe_intermediate_size=24, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                          num_experts=8, num_experts_per_tok=2,
                          max_position_embeddings=128, norm_topk_prob=True)


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float32), ("cuda", torch.bfloat16)])
def test_real_qwen_block_no_cap_matches_original_and_dtype(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(4)
    block = Qwen3MoeSparseMoeBlock(config()).to(device=device, dtype=dtype).eval()
    hidden = torch.randn(2, 12, 32, device=device, dtype=dtype)
    expected, logits = block(hidden)
    actual = execute_plan(block, hidden, build_plan(logits, 2, "td", 4))
    torch.testing.assert_close(actual, expected, atol=2e-7 if dtype == torch.float32 else 1e-3,
                               rtol=1e-5 if dtype == torch.float32 else 1e-2)
    assert actual.dtype == hidden.dtype


def test_controller_preserves_baseline_and_can_remove():
    torch.manual_seed(5)
    model = Qwen3MoeForCausalLM(config()).eval()
    ids = torch.randint(0, 64, (1, 16))
    with torch.inference_mode():
        baseline = model(ids).logits
        controller = CapacityController("baseline")
        assert controller.install(model) == 2
        torch.testing.assert_close(model(ids).logits, baseline, atol=0, rtol=0)
        controller.set_policy("td", 4)
        torch.testing.assert_close(model(ids).logits, baseline, atol=2e-7, rtol=1e-5)
        controller.capture = True
        controller.set_policy("td", 1)
        constrained = model(ids).logits
        assert torch.isfinite(constrained).all()
        assert len(controller.records) == 2
        assert all(r["max_load"] <= r["capacity"] for r in controller.records)
        controller.remove()
        torch.testing.assert_close(model(ids).logits, baseline, atol=0, rtol=0)


def test_hooked_old_forward_is_patched_without_bypassing_wrapper():
    block = Qwen3MoeSparseMoeBlock(config()).eval()
    original = block.forward
    calls = []

    class ObservedHook(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            calls.append("pre")
            return args, kwargs

        def post_forward(self, module, output):
            calls.append("post")
            return output

    add_hook_to_module(block, ObservedHook())
    outer_forward = block.forward
    controller = CapacityController("td", 0)
    controller.install(block)
    hidden = torch.randn(1, 4, 32)
    output, logits = block(hidden)
    assert calls == ["pre", "post"]
    assert block.forward == outer_forward
    assert not output.any()
    assert logits.shape == (4, 8)
    controller.remove()
    assert block._old_forward == original
    assert block.forward == outer_forward


def test_capture_optional_baseline_uses_original_output():
    block = Qwen3MoeSparseMoeBlock(config()).eval()
    hidden = torch.randn(1, 8, 32)
    expected = block(hidden)
    controller = CapacityController("baseline", capture=True)
    controller.install(block)
    actual = block(hidden)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert controller.records[0]["kept_routes"] == 16
    controller.capture = False
    block(hidden)
    assert len(controller.records) == 1


def test_dense_model_rejected():
    with pytest.raises(ValueError, match="not an MoE"):
        CapacityController().install(torch.nn.Linear(4, 4))


def test_double_install_rejected():
    block = Qwen3MoeSparseMoeBlock(config())
    controller = CapacityController()
    controller.install(block)
    with pytest.raises(RuntimeError):
        controller.install(block)
    with pytest.raises(RuntimeError):
        CapacityController().install(block)
