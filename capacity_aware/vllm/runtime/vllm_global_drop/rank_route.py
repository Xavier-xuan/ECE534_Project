"""Nominate experts on each destination rank, then enforce per-source quotas.

For m nominations a token can invoke at most m*world_size logical experts.
All global experts are scored before nomination. Selection is training-free.
"""
import torch

from .fast_route import _empty, _geometry, stable_top8_ids


def _reference(logits, first, local, world, gamma, minimum, nominations, local_only=False):
    p = logits.float().softmax(-1)
    denom = p.topk(8).values.sum(-1)
    local_logits = logits[:, first:first+local].float()
    # Stable tie breaking on expert IDs matches Triton's leftmost argmax.
    proposed = local_logits.argsort(dim=1, descending=True, stable=True)[:, :nominations]
    eligible = torch.zeros_like(local_logits, dtype=torch.bool)
    if local_only:
        original = stable_top8_ids(logits)
        allowed = ((proposed + first)[:, :, None] == original[:, None, :]).any(-1)
        # Replicated hidden rows are assigned contiguous virtual source partitions.
        allowed.tensor_split(world, dim=0)[first // local].fill_(True)
        eligible.scatter_(1, proposed, allowed)
    else:
        eligible.scatter_(1, proposed, True)
    ranking = p[:, first:first+local].masked_fill(~eligible, -torch.inf)
    id_parts, weight_parts, valid_parts = [], [], []
    offset = 0
    for part in torch.tensor_split(ranking, world, dim=0):
        n = len(part)
        c = min(n, int(gamma * n * 8 / 128))
        for slot in range(c):
            start, stop = slot*n//c, (slot+1)*n//c
            scores, indices = part[start:stop].max(dim=0)
            token = indices + start + offset
            weight = scores / denom[token]
            ok = weight >= minimum
            id_parts.append(token)
            weight_parts.append(weight.masked_fill(~ok, 0))
            valid_parts.append(ok)
        offset += n
    return tuple(torch.stack(parts, dim=1) for parts in (id_parts, weight_parts, valid_parts))


def route_rank(logits, *, first_expert, local_experts, world_size, gamma,
               min_weight, nominations=1, layer_id=0, local_only=False):
    """Each token proposes its m highest-logit local expert(s) on every rank.

    Each expert retains the highest-probability nominated token in each
    window, if its normalized original-Qwen weight reaches min_weight.
    With local_only=True a remote nominee must be among the original top 8,
    breaking score ties by lower expert ID. A source may always expand on its
    own rank. Unfilled windows never backfill. Invalid route IDs are in bounds.
    """
    if nominations not in (1, 2) or nominations > local_experts:
        raise ValueError("nominations must be 1 or 2, within the local expert count")
    base, extra, small, large, slots, widest = _geometry(
        logits, first_expert, local_experts, world_size, gamma, min_weight)
    if not slots:
        return _empty(logits, local_experts)
    if not logits.is_cuda or widest > 128:
        return _reference(logits, first_expert, local_experts, world_size, gamma,
                          min_weight, nominations, local_only)
    from .fast_route_kernel import launch
    return launch(logits, first_expert, local_experts, world_size, base, extra,
                  small, large, slots, widest, min_weight, nominations=nominations,
                  local_only=local_only)
