"""Expert-major routing for replicated Qwen router logits and contiguous EP shards.

The balanced contiguous partitions of rows are logical source ranks. Each
source contributes the same quota to an expert regardless of its owner.
"""
from __future__ import annotations

import math

import torch


def _source_layout(rows: int, ranks: int, gamma: float, k: int, experts: int):
    size, extra = divmod(rows, ranks)
    start = 0
    for source in range(ranks):
        n = size + (source < extra)
        capacity = min(n, math.floor(gamma * n * k / experts))
        yield source, start, n, capacity
        start += n


def _striped_reference(scores, normalizer, source, offset, capacity, groups, layer_id):
    n, local = scores.shape
    # Switch to one group when a shorter residue could underfill a slot.
    g = groups if n // groups >= capacity else 1
    expert = torch.arange(local, device=scores.device)
    residue = (expert // (local // g) + layer_id + source) % g
    members = (n + g - 1 - residue) // g
    slot = torch.arange(capacity, device=scores.device)
    start = members[:, None] * slot // capacity
    stop = members[:, None] * (slot + 1) // capacity
    width = math.ceil(math.ceil(n / g) / capacity)
    lane = torch.arange(width, device=scores.device)
    pos = start[:, :, None] + lane
    row = residue[:, None, None] + pos * g
    candidates = scores[row.clamp_max(n - 1), expert[:, None, None]]
    candidates.masked_fill_(pos >= stop[:, :, None], -torch.inf)
    value, choice = candidates.max(dim=2)
    selected = residue[:, None] + (start + choice) * g
    return selected + offset, value / normalizer[selected]


def plan_routes(logits: torch.Tensor, *, first_expert: int, local_experts: int,
                world_size: int, method: str, gamma: float, k: int = 8,
                groups: int = 4, layer_id: int = 0, striped_kernel: str = "auto",
                min_weight: float = 0.0):
    """Return safe token IDs, original-top-k-normalized weights and a valid mask.

    The shape of each result is [local_experts, sum(source capacities)].
    Input rows must be real tokens, without CUDA graph padding. local_ed
    excludes remote unselected candidates via zero weights and valid=False.
    global_ed and striped_ed initially populate every slot. min_weight
    removes selected routes below the normalized weight threshold without
    filling their slots or renormalizing. Tied cutoffs for ED follow
    torch.topk; striped_ed chooses the earliest row in its slot on ties.
    """
    if logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError("Expected floating point [tokens, experts] logits")
    rows, experts = logits.shape
    if min(local_experts, world_size, k) < 1 or experts != local_experts * world_size or k > experts:
        raise ValueError("Invalid number of experts, EP ranks, or top-k")
    if first_expert % local_experts or not 0 <= first_expert < experts:
        raise ValueError("Expected aligned contiguous expert ownership")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")
    if not math.isfinite(min_weight) or not 0 <= min_weight <= 1:
        raise ValueError("min_weight must be finite and in [0, 1]")
    if method not in {"td", "local_ed", "global_ed", "striped_ed"}:
        raise ValueError(f"Unknown routing method: {method}")
    if method == "striped_ed" and (groups < 1 or local_experts % groups):
        raise ValueError("groups must divide the experts per rank")
    if striped_kernel not in {"auto", "torch", "triton"}:
        raise ValueError(f"Unknown striped selection kernel: {striped_kernel}")

    layout = list(_source_layout(rows, world_size, gamma, k, experts))
    total = sum(item[3] for item in layout)
    device = logits.device
    ids = torch.empty((local_experts, total), dtype=torch.long, device=device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    valid = torch.ones_like(ids, dtype=torch.bool)
    if not total:
        return ids, weights, valid

    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    top_probs, top_ids = probs.topk(k, dim=-1)
    denom = top_probs.sum(dim=-1)
    scores = probs[:, first_expert:first_expert + local_experts]
    owner = first_expert // local_experts
    if method in {"td", "local_ed"}:
        original = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, top_ids, True)
        original = original[:, first_expert:first_expert + local_experts]

    fused = None
    if method == "striped_ed" and striped_kernel != "torch":
        if device.type == "cuda":
            try:
                from .striped_triton import select_slots as fused
            except ModuleNotFoundError as exc:
                if exc.name != "triton" or striped_kernel == "triton":
                    raise
        elif striped_kernel == "triton":
            raise ValueError("Triton selection requires CUDA tensors")

    slot_start = 0
    for source, offset, n, capacity in layout:
        if not capacity:
            continue
        slab = scores[offset:offset+n]
        slot = slice(slot_start, slot_start + capacity)
        if method == "striped_ed":
            g = groups if n // groups >= capacity else 1
            width = math.ceil(math.ceil(n / g) / capacity)
            # Wide reductions are rare at normal capacity factors. Bound one
            # Triton program's scratch footprint for extreme low gamma.
            if fused is not None and width <= 128:
                fused(slab, denom[offset:offset+n], ids, weights, slot_start,
                      offset, capacity, g, (layer_id + source) % g)
            else:
                ids[:, slot], weights[:, slot] = _striped_reference(
                    slab, denom[offset:offset+n], source, offset, capacity, g, layer_id)
        else:
            if method == "td" or (method == "local_ed" and source != owner):
                slab = slab.masked_fill(~original[offset:offset+n], -torch.inf)
            values, selected = slab.topk(capacity, dim=0)
            admitted = values.isfinite()
            selected = selected.T + offset
            ids[:, slot] = selected
            valid[:, slot] = admitted.T
            weights[:, slot] = values.masked_fill(~admitted, 0).T / denom[selected]
        slot_start += capacity
    if min_weight > 0:
        valid.logical_and_(weights >= min_weight)
        weights.masked_fill_(~valid, 0)
    return ids, weights, valid
