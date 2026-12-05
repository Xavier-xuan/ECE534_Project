"""Spend only the free rows in already occupied 32-row expert GEMM tiles."""
import torch


def apply_tile_budget(ids, weights, valid, tokens, *, anchor_only=False, tile_size=32):
    """Rows are per destination expert after window selection across all logical sources.

    Prefer weak routes for tokens with fewer strong routes on this destination.
    The winner's original weight still determines its model contribution.
    """
    if tile_size < 1 or tokens < 0:
        raise ValueError("Expected positive tile size and nonnegative token count")
    strong = valid & (weights >= 0.125)
    if weights.size(1) and not anchor_only:
        strong_counts = strong.sum(dim=1, keepdim=True)
        spare = (-strong_counts) % tile_size
        cover = torch.zeros(tokens, dtype=torch.int32, device=ids.device)
        cover.scatter_add_(0, ids.reshape(-1), strong.to(torch.int32).reshape(-1))
        priority = weights / (1 + cover[ids])
        weak = valid & ~strong
        offered, indices = priority.masked_fill(~weak, -torch.inf).topk(
            min(tile_size - 1, weights.size(1)), dim=1)
        grants = (torch.arange(offered.size(1), device=ids.device) < spare) & offered.isfinite()
        extra = torch.zeros_like(strong).scatter_(1, indices, grants)
        kept = strong | extra
    else:
        kept = strong
    return ids, weights.masked_fill(~kept, 0), kept
