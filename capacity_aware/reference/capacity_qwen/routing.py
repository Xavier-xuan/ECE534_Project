"""Capacity-constrained routing from arXiv:2503.05066v5, Appendix E.

These functions operate on actual router logits. They do not model distributed
communication, and a load-reduction ratio is not an inference speedup.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch


@dataclass
class RoutePlan:
    weights: torch.Tensor
    candidate_mask: torch.Tensor
    kept_mask: torch.Tensor
    capacity: int | None
    original_mask: torch.Tensor
    top_k: int
    method: str
    normalization: str
    capacity_factor: float


def validate_policy(method: str, capacity_factor: float, normalization: str) -> None:
    if method not in {"baseline", "td", "ed", "ed_global", "ed_global_packed", "ed_budget"}:
        raise ValueError("method must be 'baseline', 'td', 'ed', 'ed_global', 'ed_global_packed', or 'ed_budget'")
    if normalization not in {"qwen", "paper"}:
        raise ValueError("normalization must be 'qwen' or 'paper'")
    if math.isnan(float(capacity_factor)) or float(capacity_factor) < 0:
        raise ValueError("capacity_factor must be nonnegative (positive infinity is allowed)")


def packed_global_routes(logits, top_k, count, normalization):
    """Return [expert, slot] source token IDs and selected Global ED weights.

    The column top-k uses the same dimensions, scores and sorted option as the
    dense plan (including tied scores). No dense candidate/kept mask or where.
    """
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    tokens, experts = probs.shape
    if count == tokens:
        ids = torch.arange(tokens, device=logits.device)[:, None].expand(tokens, experts)
    else:
        ids = probs.topk(count, dim=0).indices
    selected = probs.gather(0, ids)
    if normalization == "qwen":
        denom = probs.topk(top_k, dim=1).values.sum(dim=1, keepdim=True).clamp_min(torch.finfo(probs.dtype).tiny)
        selected = selected / denom.flatten()[ids]
    return ids.T.contiguous(), selected.T.contiguous()


def build_plan(
    logits: torch.Tensor,
    top_k: int,
    method: str = "td",
    capacity_factor: float = 1.0,
    normalization: str = "qwen",
    local_experts: Iterable[int] | None = None,
) -> RoutePlan:
    """Create an exact, per-expert top-C route mask.

    Capacity uses floor, as in the paper's Appendix E; it can be zero for small
    decode batches. ED adds all local experts, defaults to every expert on this
    single GPU, and does not truncate the result back to top-k.

    ``qwen`` divides probabilities by the ORIGINAL top-k probability sum before
    filtering. Thus unchanged routes retain their baseline Qwen3 weights.
    ``paper`` uses unnormalized softmax probabilities from Appendix E. Neither
    mode renormalizes after dropping routes.
    """
    validate_policy(method, capacity_factor, normalization)
    if logits.ndim != 2 or not torch.is_floating_point(logits):
        raise ValueError("logits must be a floating-point [tokens, experts] tensor")
    tokens, experts = logits.shape
    if not isinstance(top_k, int) or not 1 <= top_k <= experts:
        raise ValueError("top_k must be an integer in [1, number of experts]")
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    top_probs, top_ids = probs.topk(top_k, dim=-1)
    original = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, top_ids, True)
    # Global ED opens every expert column; the same source top-C and weights apply.
    candidates = torch.ones_like(original) if method in {"ed_global", "ed_global_packed"} else original.clone()
    if method == "ed":
        ids = list(range(experts)) if local_experts is None else list(local_experts)
        if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < experts for i in ids):
            raise ValueError("local_experts must contain valid integer expert IDs")
        if ids:
            candidates[:, sorted(set(ids))] = True
    capacity = None
    kept = candidates.clone()
    if method != "baseline" and math.isfinite(float(capacity_factor)):
        capacity = math.floor(float(capacity_factor) * tokens * top_k / experts)
        selected_count = min(capacity, tokens)
        if selected_count == 0:
            kept = torch.zeros_like(candidates)
        elif selected_count < tokens:
            ranking = probs.masked_fill(~candidates, float("-inf"))
            keep_ids = ranking.topk(selected_count, dim=0).indices
            capacity_mask = torch.zeros_like(candidates).scatter_(0, keep_ids, True)
            kept = candidates & capacity_mask
    # Freeze admitted originals. In one refill round only deficient tokens
    # compete for the remaining source quota of experts outside their top-k.
    if method == "ed_budget" and capacity is not None and 0 < capacity < tokens and experts > top_k:
        deficit = top_k - kept.sum(dim=1)
        spare = capacity - kept.sum(dim=0)
        eligible = (~original) & (deficit[:, None] > 0) & (spare[None, :] > 0)
        extra_count = min(4, experts - top_k)
        extra_scores, extra_ids = probs.masked_fill(~eligible, -torch.inf).topk(extra_count, dim=1)
        proposed = torch.zeros_like(original).scatter_(1, extra_ids, extra_scores.isfinite())
        candidates |= proposed

        winners = probs.masked_fill(~proposed, -torch.inf).topk(capacity, dim=0).indices
        within_quota = torch.arange(capacity, device=logits.device)[:, None] < spare
        granted = torch.zeros_like(original).scatter_(0, winners, within_quota) & proposed
        # extra_ids are in descending score order. Keep only the best offers
        # that fit each token's deficit; unclaimed grants expire this round.
        offers = granted.gather(1, extra_ids)
        accept = offers & (offers.cumsum(dim=1) <= deficit[:, None])
        kept |= torch.zeros_like(original).scatter_(1, extra_ids, accept)
    values = probs
    if normalization == "qwen":
        values = probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(probs.dtype).tiny)
    weights = values.masked_fill(~kept, 0.0)
    return RoutePlan(weights, candidates, kept, capacity, original, top_k, method, normalization, float(capacity_factor))


def summarize_plan(plan: RoutePlan) -> dict:
    """Synchronize and summarize one layer call; keep outside timed sections."""
    loads = plan.kept_mask.sum(dim=0).detach().cpu().tolist()
    original_loads = plan.original_mask.sum(dim=0).detach().cpu().tolist()
    token_loads = plan.kept_mask.sum(dim=1).detach().cpu().tolist()
    candidate_count = int(plan.candidate_mask.sum().item())
    kept_count = int(sum(loads))
    original_count = int(sum(original_loads))
    original_kept = int((plan.kept_mask & plan.original_mask).sum().item())
    tokens, experts = plan.weights.shape
    mean = kept_count / experts
    variance = sum((x - mean) ** 2 for x in loads) / experts
    original_mean = original_count / experts
    original_variance = sum((x - original_mean) ** 2 for x in original_loads) / experts
    peak = max(loads, default=0)
    original_peak = max(original_loads, default=0)
    return {
        "method": plan.method,
        "normalization": plan.normalization,
        "capacity_factor": plan.capacity_factor if math.isfinite(plan.capacity_factor) else "inf",
        "capacity": plan.capacity,
        "num_tokens": tokens,
        "num_experts": experts,
        "top_k": plan.top_k,
        "candidate_routes": candidate_count,
        "kept_routes": kept_count,
        "dropped_candidate_routes": candidate_count - kept_count,
        "candidate_drop_fraction": (candidate_count - kept_count) / candidate_count if candidate_count else 0.0,
        "original_topk_routes": original_count,
        "original_topk_kept_routes": original_kept,
        "original_topk_dropped_routes": original_count - original_kept,
        "original_topk_drop_fraction": (original_count - original_kept) / original_count if original_count else 0.0,
        "added_routes": kept_count - original_kept,
        "zero_expert_tokens": sum(x == 0 for x in token_loads),
        "zero_expert_fraction": sum(x == 0 for x in token_loads) / tokens if tokens else 0.0,
        "mean_experts_per_token": kept_count / tokens if tokens else 0.0,
        "max_experts_per_token": max(token_loads, default=0),
        "expert_loads": loads,
        "original_expert_loads": original_loads,
        "max_load": peak,
        "mean_load": mean,
        "cv_load": math.sqrt(variance) / mean if mean else 0.0,
        "original_max_load": original_peak,
        "original_mean_load": original_mean,
        "original_cv_load": math.sqrt(original_variance) / original_mean if original_mean else 0.0,
        "max_load_ratio_proxy": original_peak / peak if peak else None,
    }


def execute_plan(block, hidden_states: torch.Tensor, plan: RoutePlan) -> torch.Tensor:
    """Dispatch retained routes through a Qwen3MoeSparseMoeBlock's real experts.

    The regular expert calls retain Accelerate's per-module device hooks.
    """
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape [batch, sequence, hidden]")
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    if plan.weights.shape != (flat.shape[0], len(block.experts)):
        raise ValueError("route plan shape does not match hidden states and experts")
    result = torch.zeros_like(flat)
    weights = plan.weights.to(dtype=flat.dtype, device=flat.device)
    for expert_id, expert in enumerate(block.experts):
        token_ids = torch.where(plan.kept_mask[:, expert_id])[0]
        if token_ids.numel() == 0:
            continue
        expert_output = expert(flat.index_select(0, token_ids))
        weighted = expert_output * weights[token_ids, expert_id, None]
        result.index_add_(0, token_ids, weighted.to(dtype=flat.dtype, device=flat.device))
    return result.reshape_as(hidden_states)
