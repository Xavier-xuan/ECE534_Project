"""Run on one GPU in the vLLM 0.11.0 environment before starting a full model."""
import json

import torch
import torch.nn.functional as F

from .experts import local_moe


@torch.inference_mode()
def main():
    generator = torch.Generator(device="cuda").manual_seed(347)
    def randn(*shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)

    hidden = randn(119, 128)
    w13 = randn(4, 2 * 64, 128) / 12
    w2 = randn(4, 128, 64) / 8
    ids = torch.randint(119, (4, 107), generator=generator, device="cuda")
    weights = torch.rand(ids.shape, generator=generator, device="cuda")
    valid = torch.rand(ids.shape, generator=generator, device="cuda") > 0.32
    valid[0] = False
    # Invalid slots deliberately carry nonzero weights. Ensure the kernel
    # uses the validity/count metadata and never accumulates these slots.
    expected = torch.zeros_like(hidden, dtype=torch.float32)
    for expert in range(4):
        rows = ids[expert, valid[expert]]
        x = hidden.index_select(0, rows)
        gate, up = F.linear(x, w13[expert]).float().chunk(2, dim=1)
        activation = (F.silu(gate) * up).to(hidden.dtype)
        out = F.linear(activation, w2[expert]).float()
        expected.index_add_(0, rows, out * weights[expert, valid[expert], None])
    expected = expected.to(hidden.dtype).float()
    actual = local_moe(hidden, w13, w2, ids, weights, valid, chunk=47).float()
    torch.testing.assert_close(actual, expected, rtol=0.035, atol=0.025)
    zeros = local_moe(hidden, w13, w2, ids[:, :0], weights[:, :0], valid[:, :0])
    assert torch.count_nonzero(zeros).item() == 0
    record = {"check": "masked_batched_expert_cuda", "gpu": torch.cuda.get_device_name(),
              "max_absolute_error": (actual - expected).abs().max().item(),
              "relative_l2": ((actual - expected).norm() / expected.norm()).item(),
              "valid_routes": valid.sum().item()}
    print(json.dumps(record))
    return record


if __name__ == "__main__":
    main()
