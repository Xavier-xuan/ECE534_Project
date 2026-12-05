"""Capacity-aware rank nominations with optional prompt-readout and top-4 priority."""
import torch

from .fast_route import _empty, _geometry, stable_top8_ids
from .rank_route import route_rank


def _reference(probs, original_ids, original_weights, nominations, terminal, first, local,
               world, gamma, prefer_top4):
    # Direct CPU reference using disjoint expert dictionaries to resolve intersections.
    n = len(probs)
    nom_ids, nom_weights, nom_valid = nominations
    terms = set(terminal.tolist())
    rows_by_expert = [[] for _ in range(local)]
    sources = torch.tensor_split(torch.arange(n), world)
    for expert in range(local):
        offers = {t: float(w) for t, w in zip(nom_ids[expert,nom_valid[expert]].tolist(),
                                              nom_weights[expert,nom_valid[expert]].tolist())}
        for source in sources:
            cap = min(len(source), int(gamma*len(source)*8/128))
            forced, ordinary = [], []
            for t in source.tolist():
                original = original_ids[t].tolist()
                rank = original.index(first+expert) if first+expert in original else 8
                if t in terms:
                    if rank < 8:
                        forced.append((t, float(original_weights[t,rank])))
                elif prefer_top4 and rank < 4:
                    ordinary.append((rank, -float(probs[t,first+expert]), t, float(original_weights[t,rank])))
                elif t in offers:
                    ordinary.append((4, -float(probs[t,first+expert]), t, offers[t]))
            kept = sorted(ordinary)[:max(0,cap-len(forced))]
            rows_by_expert[expert].extend(forced + [(t,w) for _,_,t,w in kept])
    width = max(map(len, rows_by_expert), default=0)
    ids = torch.zeros(local,width,dtype=torch.long)
    ws = torch.zeros(local,width)
    valid = torch.zeros(local,width,dtype=torch.bool)
    for expert, pairs in enumerate(rows_by_expert):
        if pairs:
            tokens, weights = zip(*pairs)
            ids[expert,:len(pairs)] = torch.tensor(tokens)
            ws[expert,:len(pairs)] = torch.tensor(weights)
            valid[expert,:len(pairs)] = True
    return ids, ws, valid


def route_protected(logits, *, first_expert, local_experts, world_size, gamma, min_weight,
                    prefer_top4, terminal_indices=None, layer_id=0, original_top8=None):
    """Return expert-major rows. Terminal rows retain exactly all stock IDs/weights.

    Reserve their slots in each source/expert quota. If their mandatory assignments
    alone exceed the quota, retain them all and admit no ordinary rows there. For
    other tokens, rank original top-4 before existing GED nominations, with original
    rank, full gate probability and token position as successive tie breakers.
    EP4 limits ordinary rows to four preferred plus four nominations.
    """
    geometry = _geometry(logits, first_expert, local_experts, world_size, gamma, min_weight)
    if world_size != 4:
        raise ValueError("The eight-call bound assumes EP4")
    if not logits.size(0):
        return _empty(logits,local_experts)
    if terminal_indices is None:
        terminal_indices = torch.empty(0,dtype=torch.long,device=logits.device)
    if (terminal_indices.ndim != 1 or terminal_indices.device != logits.device
            or terminal_indices.dtype not in (torch.int32,torch.int64)):
        raise ValueError("Expected exact 1D terminal row indices on the logits device")
    terminal_indices = terminal_indices.long().contiguous()
    nominations = route_rank(logits, first_expert=first_expert, local_experts=local_experts,
                             world_size=world_size, gamma=gamma, min_weight=min_weight, layer_id=layer_id)
    if not prefer_top4 and not terminal_indices.numel():
        return nominations
    probs = logits.softmax(dim=1,dtype=torch.float32)
    if original_top8 is None:
        ids = stable_top8_ids(logits)
        ws = probs.gather(1,ids)
        ws = ws / ws.sum(1,keepdim=True)
    else:
        ws, ids = original_top8
        if (ws.shape != (len(logits),8) or ids.shape != ws.shape or
                ids.device != logits.device or ws.device != logits.device):
            raise ValueError("Expected the stock router's [tokens,8] weights and IDs")
        if prefer_top4:
            # Use the genuine gate logits, retaining the supplied order on score ties.
            perm = logits.gather(1,ids.long()).argsort(dim=1,descending=True,stable=True)
            ws, ids = ws.gather(1,perm), ids.gather(1,perm)
    if not logits.is_cuda:
        return _reference(probs,ids,ws,nominations,terminal_indices,first_expert,local_experts,
                          world_size,gamma,prefer_top4)
    from .protected_kernel import allocate
    return allocate(probs,ids.contiguous(),ws.contiguous(),nominations,terminal_indices,
                    first_expert,local_experts,world_size,geometry,prefer_top4)
