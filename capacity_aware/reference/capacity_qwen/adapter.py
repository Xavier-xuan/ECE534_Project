"""Reversible Qwen3-MoE forward adapter with an untouched baseline path."""
from __future__ import annotations

import types
from typing import Iterable

import torch

from .routing import build_plan, execute_plan, summarize_plan, validate_policy


class CapacityController:
    """Install AFTER model loading/Accelerate dispatch, before inference.

    Supported target: Transformers 4.57.1 Qwen3MoeSparseMoeBlock (ModuleList
    experts and a tensor-logit linear gate). A hooked block's ``_old_forward``
    is patched so Accelerate's outer placement/offload wrapper stays active.
    Capture computes JSON statistics and synchronizes tensors, so disable it
    during latency measurement.
    """

    def __init__(self, method="td", capacity_factor=1.0, normalization="qwen", capture=False,
                 local_experts: Iterable[int] | None = None):
        self.records: list[dict] = []
        self.capture = capture
        self.local_experts = None if local_experts is None else tuple(local_experts)
        self._patches: list[tuple] = []
        self.set_policy(method, capacity_factor, normalization)

    def set_policy(self, method="td", capacity_factor=1.0, normalization="qwen"):
        validate_policy(method, capacity_factor, normalization)
        self.method = method
        self.capacity_factor = float(capacity_factor)
        self.normalization = normalization
        return self

    def install(self, model) -> int:
        if self._patches:
            raise RuntimeError("controller is already installed; remove it before reinstalling")
        targets = [(name, block) for name, block in model.named_modules()
                   if block.__class__.__name__ == "Qwen3MoeSparseMoeBlock"]
        if not targets:
            raise ValueError("No Qwen3MoeSparseMoeBlock found. A dense Qwen3 model is not an MoE reproduction.")
        for name, block in targets:
            if hasattr(block, "_capacity_qwen_controller"):
                raise RuntimeError(f"{name}: a capacity controller is already installed")
            if not isinstance(block.experts, torch.nn.ModuleList) or not hasattr(block, "top_k"):
                raise TypeError("Unsupported Qwen3 MoE layout; use the pinned Transformers version")
        for name, block in targets:
            attr = "_old_forward" if callable(getattr(block, "_old_forward", None)) else "forward"
            original = getattr(block, attr)
            had_instance_attr = attr in block.__dict__
            instance_value = block.__dict__.get(attr)

            def wrapped(this, hidden_states, *args, _original=original, _name=name, **kwargs):
                if self.method == "baseline":
                    output = _original(hidden_states, *args, **kwargs)
                    if self.capture:
                        if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
                            logits = output[1]
                        else:
                            logits = this.gate(hidden_states.reshape(-1, hidden_states.shape[-1]))
                        plan = build_plan(logits, this.top_k, "baseline", self.capacity_factor,
                                          "qwen" if this.norm_topk_prob else "paper")
                        self.records.append({"layer": _name, **summarize_plan(plan)})
                    return output
                if args or kwargs:
                    raise TypeError("Unexpected arguments for the pinned Qwen3 MoE block forward")
                if self.normalization == "qwen" and not this.norm_topk_prob:
                    raise ValueError("This Qwen model has norm_topk_prob=False; choose normalization='paper'")
                logits = this.gate(hidden_states.reshape(-1, hidden_states.shape[-1]))
                plan = build_plan(logits, this.top_k, self.method, self.capacity_factor,
                                  self.normalization, self.local_experts)
                output = execute_plan(this, hidden_states, plan)
                if self.capture:
                    self.records.append({"layer": _name, **summarize_plan(plan)})
                return output, logits

            setattr(block, attr, types.MethodType(wrapped, block))
            block._capacity_qwen_controller = self
            self._patches.append((block, attr, had_instance_attr, instance_value))
        return len(self._patches)

    def remove(self) -> None:
        for block, attr, had_instance_attr, instance_value in reversed(self._patches):
            if had_instance_attr:
                setattr(block, attr, instance_value)
            else:
                delattr(block, attr)
            delattr(block, "_capacity_qwen_controller")
        self._patches.clear()
