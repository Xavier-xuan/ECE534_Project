"""Inference-only, source-capacity expert parallelism for Qwen3 MoE.

Each rank keeps the complete gate and ONLY its contiguous expert shard. Inputs
are independent token shards, not replicated tokens. Capacity selection occurs
at the token's source rank before all-to-all. Local Expanded Drop adds only experts
owned by that source rank; ed_global admits candidates from every shard.

The generic transport exchanges variable split sizes with a host synchronization.
Packed Global ED computes its splits once per batch and sends only floating
point payloads in expert-major order. Both paths execute experts in a Python loop.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch
import torch.distributed as dist
from torch import nn

from .routing import build_plan, packed_global_routes, summarize_plan, validate_policy


_NO_TIMER = nullcontext()


def shard_expert_ids(num_experts: int, rank: int, world_size: int) -> tuple[int, ...]:
    """Global expert IDs owned by a rank, with equal contiguous shards."""
    values = (num_experts, rank, world_size)
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
        raise ValueError("num_experts, rank, and world_size must be integers")
    if num_experts < 1 or world_size < 1 or num_experts % world_size:
        raise ValueError("num_experts must be positive and divisible by world_size")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    count = num_experts // world_size
    return tuple(range(rank * count, (rank + 1) * count))


@dataclass(frozen=True)
class PackedLayout:
    """Host split sizes for one batch and a single fixed policy/partition."""
    tokens: tuple
    gamma: float
    capacities: tuple
    send: tuple
    recv: tuple
    local_start: int

    @classmethod
    def make(cls, counts, module):
        counts = tuple(counts)
        if len(counts) != module.world_size or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("Expected a nonnegative integer token count for every source rank")
        gamma = module.capacity_factor
        capacities = tuple(min(n, math.floor(gamma * n * module.top_k / module.num_experts))
                           if math.isfinite(gamma) else n for n in counts)
        own = module.experts_per_rank
        rank = module.rank
        send = tuple(0 if peer == rank else own * capacities[rank] for peer in range(module.world_size))
        recv = tuple(0 if peer == rank else own * c for peer, c in enumerate(capacities))
        return cls(counts, gamma, capacities, send, recv, rank * own * capacities[rank])


class ExpertParallelMoE(nn.Module):
    """Qwen3 sparse MLP with real all-to-all and a local expert ModuleDict.

    ``experts`` is keyed by GLOBAL integer expert ID. Its keys must equal the
    rank's ownership interval. Constructor validation happens before inference;
    all ranks must construct compatible modules and call forwards in lockstep.

    Statistics are local to this rank. ``expert_loads`` from summarize_plan is
    a SOURCE-rank assignment vector over all experts. ``executed_expert_loads``
    counts routes actually executed here, in ``local_expert_ids`` order, summed
    over all sources. Destination loads can therefore be bounded by the sum of
    source capacities, not by one source's capacity. There is no second drop.

    Forward always disables autograd. This module is for inference only.
    """

    def __init__(self, gate: nn.Module, experts: Mapping[int, nn.Module],
                 num_experts: int, top_k: int, rank: int, world_size: int,
                 normalization: str = "qwen", method: str = "baseline",
                 capacity_factor: float = 1.0, group=None):
        super().__init__()
        owned = shard_expert_ids(num_experts, rank, world_size)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be an integer in [1, num_experts]")
        if not isinstance(gate, nn.Module):
            raise TypeError("gate must be a torch.nn.Module")
        if any(not isinstance(key, int) or isinstance(key, bool) for key in experts):
            raise ValueError("experts must use global integer expert IDs")
        if set(experts) != set(owned):
            raise ValueError(f"rank {rank} must contain exactly expert IDs {owned}")
        if any(not isinstance(expert, nn.Module) for expert in experts.values()):
            raise TypeError("Every expert must be a torch.nn.Module")
        if dist.is_initialized():
            if dist.get_world_size(group) != world_size or dist.get_rank(group) != rank:
                raise ValueError("Explicit rank/world_size do not match the process group")
        self.gate = gate
        # Global string keys preserve checkpoint names: experts.32.gate_proj.weight.
        self.experts = nn.ModuleDict({str(expert_id): experts[expert_id] for expert_id in owned})
        self.num_experts = num_experts
        self.top_k = top_k
        self.rank = rank
        self.world_size = world_size
        self.experts_per_rank = num_experts // world_size
        self.local_expert_ids = owned
        self.group = group
        self.capture = False
        self.records: list[dict] = []
        self.phase_timer = None
        self.packed_layout = None
        # Temporary, source-local selection for padded independent sequences.
        # Set through ep_loading.active_moe_tokens so every layer sees the same
        # real-token set and the previous state is restored after inference.
        self.active_token_indices = None
        self.active_token_extent = None
        self.set_policy(method, capacity_factor, normalization)

    def set_policy(self, method="baseline", capacity_factor=1.0, normalization="qwen"):
        validate_policy(method, capacity_factor, normalization)
        self.method = method
        self.capacity_factor = float(capacity_factor)
        self.normalization = normalization
        return self

    def _execute_owned(self, hidden, expert_ids, weights):
        """Execute each owned expert once on combined local + received routes."""
        output = torch.zeros_like(hidden)
        executed_loads = []
        for expert_id in self.local_expert_ids:
            positions = torch.where(expert_ids == expert_id)[0]
            if self.capture:
                executed_loads.append(positions.numel())
            if positions.numel() == 0:
                continue
            value = self.experts[str(expert_id)](hidden.index_select(0, positions))
            weighted = value * weights.index_select(0, positions).unsqueeze(-1)
            output.index_copy_(0, positions, weighted.to(dtype=hidden.dtype))
        return output, executed_loads

    @torch.no_grad()
    def forward(self, hidden_states):
        if hidden_states.ndim != 3 or not torch.is_floating_point(hidden_states):
            raise ValueError("hidden_states must be floating point [batch, sequence, hidden]")
        if self.world_size > 1 and not dist.is_initialized():
            raise RuntimeError("Initialize torch.distributed before multi-rank EP inference")
        with self._phase("routing"):
            input_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            active = self.active_token_indices
            if active is None:
                flat = input_flat
            else:
                if active.device != hidden_states.device:
                    raise ValueError("active token indices must be on the hidden-state device")
                if self.active_token_extent is None or self.active_token_extent > input_flat.shape[0]:
                    raise ValueError("active token indices exceed the current input slots")
                # Padding must never enter the gate, expert capacity competition or
                # dispatch. An empty source still participates in every collective
                # below and can execute experts for tokens received from peers.
                flat = input_flat.index_select(0, active)
            logits = self.gate(flat)
            if logits.shape != (flat.shape[0], self.num_experts):
                raise ValueError("gate must return [local_tokens, num_experts]")
            if self.method == "ed_global_packed":
                layout = self.packed_layout
                if layout is None and self.world_size == 1:
                    layout = PackedLayout.make([flat.shape[0]], self)
                if layout is None or layout.tokens[self.rank] != flat.shape[0] or layout.gamma != self.capacity_factor:
                    raise ValueError("Packed Global ED requires current per-source real token counts; use packed_source_counts")
                indices, weights = packed_global_routes(logits, self.top_k, layout.capacities[self.rank], self.normalization)
            else:
                plan = build_plan(logits, self.top_k, self.method, self.capacity_factor,
                                  self.normalization, local_experts=self.local_expert_ids)

        if self.method == "ed_global_packed":
            result = self._forward_packed(flat, indices, weights, layout)
            if self.capture:
                self._record_packed(logits, indices, layout, input_flat.shape[0], flat.shape[1], flat.element_size())
        else:
            result = self._forward_generic(flat, plan, input_flat.shape[0])
        if active is not None:
            padded_result = torch.zeros_like(input_flat)
            padded_result.index_copy_(0, active, result)
            padded_logits = logits.new_zeros((input_flat.shape[0], self.num_experts))
            padded_logits.index_copy_(0, active, logits)
            result, logits = padded_result, padded_logits
        return result.reshape_as(hidden_states), logits

    def _phase(self, label):
        return _NO_TIMER if self.phase_timer is None else self.phase_timer(label)

    def _forward_generic(self, flat, plan, input_slots):
        with self._phase("dispatch"):
            token_ids, expert_ids = torch.where(plan.kept_mask)
            owners = torch.div(expert_ids, self.experts_per_rank, rounding_mode="floor")
            local = owners == self.rank
            local_tokens = token_ids[local]
            local_experts = expert_ids[local]
            # Match Qwen's routing-weight cast before multiplication by expert output.
            local_weights = plan.weights[local_tokens, local_experts].to(flat.dtype)

            remote_tokens = token_ids[~local]
            remote_experts = expert_ids[~local]
            remote_owners = owners[~local]
            order = torch.argsort(remote_owners, stable=True)
            remote_tokens = remote_tokens.index_select(0, order)
            remote_experts = remote_experts.index_select(0, order)
            remote_owners = remote_owners.index_select(0, order)
            send_counts_tensor = torch.bincount(remote_owners, minlength=self.world_size)
            recv_counts_tensor = torch.empty_like(send_counts_tensor)

            if self.world_size > 1:
                # Every rank participates, including ranks with no input/remote routes.
                dist.all_to_all_single(recv_counts_tensor, send_counts_tensor, group=self.group)
            else:
                recv_counts_tensor.zero_()
            send_counts = send_counts_tensor.cpu().tolist()
            recv_counts = recv_counts_tensor.cpu().tolist()
            sent, received = sum(send_counts), sum(recv_counts)
            hidden_size = flat.shape[-1]

            # One floating point payload includes hidden vectors plus their weight.
            # Expert IDs travel as int64, avoiding precision loss in BF16 metadata.
            send_payload = flat.new_empty((sent, hidden_size + 1))
            send_payload[:, :hidden_size] = flat.index_select(0, remote_tokens)
            send_payload[:, hidden_size] = plan.weights[remote_tokens, remote_experts].to(flat.dtype)
            recv_payload = flat.new_empty((received, hidden_size + 1))
            recv_experts = torch.empty(received, device=flat.device, dtype=torch.long)
            if self.world_size > 1:
                dist.all_to_all_single(recv_payload, send_payload,
                                       output_split_sizes=recv_counts, input_split_sizes=send_counts,
                                       group=self.group)
                dist.all_to_all_single(recv_experts, remote_experts.contiguous(),
                                       output_split_sizes=recv_counts, input_split_sizes=send_counts,
                                       group=self.group)

            local_count = local_tokens.numel()
            owned_hidden = torch.cat((flat.index_select(0, local_tokens), recv_payload[:, :hidden_size]), dim=0)
            owned_experts = torch.cat((local_experts, recv_experts), dim=0)
            owned_weights = torch.cat((local_weights, recv_payload[:, hidden_size]), dim=0)
        with self._phase("expert"):
            owned_output, executed_loads = self._execute_owned(owned_hidden, owned_experts, owned_weights)
        with self._phase("return_combine"):
            returned_output = flat.new_empty((sent, hidden_size))
            if self.world_size > 1:
                # Reverse the dispatch. Returned order matches remote_tokens above.
                dist.all_to_all_single(returned_output, owned_output[local_count:].contiguous(),
                                       output_split_sizes=send_counts, input_split_sizes=recv_counts,
                                       group=self.group)
            result = torch.zeros_like(flat)
            result.index_add_(0, local_tokens, owned_output[:local_count])
            result.index_add_(0, remote_tokens, returned_output)
        if self.capture:
            original = plan.original_mask[token_ids, expert_ids]
            added_remote = int(((~original) & (~local)).sum().item())
            if added_remote and self.method not in {"ed_global", "ed_budget"}:
                raise AssertionError("Expanded Drop added a nonlocal expert route")
            if send_counts[self.rank] or recv_counts[self.rank]:
                raise AssertionError("Local expert routes must not enter all-to-all")
            # Received IDs must map to experts that this rank physically owns.
            if received and not bool(((recv_experts // self.experts_per_rank) == self.rank).all().item()):
                raise AssertionError("Received a route for a non-owned expert")
            record = {
                **summarize_plan(plan),
                "num_input_slots": input_slots,
                "num_padding_tokens": input_slots - flat.shape[0],
                "rank": self.rank,
                "world_size": self.world_size,
                "capacity_scope": "per_source_rank_before_all_to_all",
                "local_expert_ids": list(self.local_expert_ids),
                "local_routes": local_count,
                "remote_send_routes": sent,
                "remote_recv_routes": received,
                "send_routes_by_rank": send_counts,
                "recv_routes_by_rank": recv_counts,
                "executed_expert_loads": executed_loads,
                "added_remote_routes": added_remote,
                # Payload bytes sent over remote paths, excluding collective
                # count-exchange metadata and any backend/protocol overhead.
                "dispatch_payload_bytes": sent * ((hidden_size + 1) * flat.element_size() + 8),
                "return_payload_bytes": received * hidden_size * flat.element_size(),
            }
            self.records.append(record)
        return result

    @staticmethod
    def _pack_rows(flat, ids, weights):
        hidden = flat.shape[1]
        payload = flat.new_empty((ids.numel(), hidden + 1))
        torch.index_select(flat, 0, ids, out=payload[:, :hidden])
        payload[:, hidden] = weights
        return payload

    def _forward_packed(self, flat, indices, weights, layout):
        hidden = flat.shape[-1]
        count = layout.capacities[self.rank]
        owned = self.experts_per_rank
        local_rows = owned * count
        begin = layout.local_start
        end = begin + local_rows
        with self._phase("dispatch"):
            token_ids, route_weights = indices.reshape(-1), weights.reshape(-1)
            local_payload = self._pack_rows(flat, token_ids[begin:end], route_weights[begin:end])
            received = flat.new_empty((sum(layout.recv), hidden + 1))
            if self.world_size > 1:
                remote_ids = torch.cat((token_ids[:begin], token_ids[end:]))
                remote_weights = torch.cat((route_weights[:begin], route_weights[end:]))
                sent = self._pack_rows(flat, remote_ids, remote_weights)
                dist.all_to_all_single(received, sent,
                                       output_split_sizes=list(layout.recv), input_split_sizes=list(layout.send),
                                       group=self.group)
            # The wire is ordered by source then by global expert ID. Turn each
            # source's block into [owned experts, its capacity, hidden+weight].
            chunks = list(received.split(layout.recv, dim=0))
            chunks[self.rank] = local_payload
            per_expert = torch.cat([chunk.reshape(owned, c, hidden + 1)
                                    for chunk, c in zip(chunks, layout.capacities, strict=True)], dim=1)
        with self._phase("expert"):
            expert_output = flat.new_empty((owned, sum(layout.capacities), hidden))
            if expert_output.shape[1]:
                for lane, expert in enumerate(self.experts.values()):
                    batch = per_expert[lane]
                    expert_output[lane] = expert(batch[:, :hidden]) * batch[:, hidden:]
        with self._phase("return_combine"):
            parts = expert_output.split(layout.capacities, dim=1)
            local_output = parts[self.rank].reshape(local_rows, hidden)
            result = torch.zeros_like(flat)
            if self.world_size > 1:
                response = flat.new_empty((sum(layout.recv), hidden))
                for peer, out in enumerate(response.split(layout.recv, dim=0)):
                    if peer != self.rank:
                        out.view(owned, layout.capacities[peer], hidden).copy_(parts[peer])
                returned = flat.new_empty((sum(layout.send), hidden))
                dist.all_to_all_single(returned, response,
                                       output_split_sizes=list(layout.send), input_split_sizes=list(layout.recv),
                                       group=self.group)
            result.index_add_(0, token_ids[begin:end], local_output)
            if self.world_size > 1:
                result.index_add_(0, remote_ids, returned)
        return result

    def _record_packed(self, logits, indices, layout, input_slots, hidden, element_size):
        # Diagnostics only. Build the mask-based reference and verify that the
        # IDs actually sent to each expert match it (including ties).
        plan = build_plan(logits, self.top_k, "ed_global_packed", self.capacity_factor, self.normalization)
        sent_mask = torch.zeros_like(plan.kept_mask).scatter_(0, indices.T, True)
        if not torch.equal(sent_mask, plan.kept_mask):
            raise AssertionError("Packed expert-major IDs differ from dense all-candidate top-C")
        added = plan.kept_mask & ~plan.original_mask
        added[:, self.local_expert_ids] = False
        sent, received = sum(layout.send), sum(layout.recv)
        self.records.append({
            **summarize_plan(plan), "num_input_slots": input_slots,
            "num_padding_tokens": input_slots - logits.shape[0],
            "rank": self.rank, "world_size": self.world_size,
            "capacity_scope": "per_source_rank_before_all_to_all",
            "local_expert_ids": list(self.local_expert_ids),
            "local_routes": self.experts_per_rank * layout.capacities[self.rank],
            "remote_send_routes": sent, "remote_recv_routes": received,
            "send_routes_by_rank": list(layout.send), "recv_routes_by_rank": list(layout.recv),
            "executed_expert_loads": [sum(layout.capacities)] * self.experts_per_rank,
            "added_remote_routes": int(added.sum().item()),
            "dispatch_payload_bytes": sent * (hidden + 1) * element_size,
            "return_payload_bytes": received * hidden * element_size,
        })
