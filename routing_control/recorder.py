"""Per-step, per-layer, per-expert token counts recorded on the GPU.

Counts go into a flat int32 buffer [max_steps, num_layers, num_experts] using
index_add_ with a device-side step counter, so recording works inside CUDA
graphs. Start/stop flips a device flag, so captured graphs need no re-capture.
"""

import json
import os

import numpy as np
import torch


class ExpertLoadRecorder:

    def __init__(self, num_layers: int, num_experts: int, max_steps: int,
                 device: torch.device):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.max_steps = max_steps
        self.last_layer = num_layers - 1
        self.counts = torch.zeros(max_steps * num_layers * num_experts,
                                  dtype=torch.int32, device=device)
        self.step = torch.zeros(1, dtype=torch.long, device=device)
        self.enabled = torch.zeros(1, dtype=torch.int32, device=device)

    def record(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        """Count one MoE layer's routed (token, slot) pairs for this step.

        topk_ids holds global logical expert ids; -1 marks padding rows.
        """
        ids = topk_ids.reshape(-1).long()
        valid = ids >= 0
        step = self.step.clamp(max=self.max_steps - 1)
        base = (step * self.num_layers + layer_id) * self.num_experts
        idx = torch.where(valid, base + ids, base)
        self.counts.index_add_(0, idx, valid.int() * self.enabled)
        if layer_id == self.last_layer:
            self.step.add_(self.enabled.long())

    def start(self) -> None:
        self.counts.zero_()
        self.step.zero_()
        self.enabled.fill_(1)

    def stop(self) -> None:
        self.enabled.fill_(0)

    def dump(self, path: str, meta: dict | None = None) -> int:
        """Save counts as int32 [steps, layers, experts]; returns num steps."""
        torch.cuda.synchronize()
        steps = int(min(self.step.item(), self.max_steps))
        counts = self.counts.view(self.max_steps, self.num_layers,
                                  self.num_experts)[:steps].cpu().numpy()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, counts=counts,
                            meta=json.dumps(meta or {}))
        return steps
