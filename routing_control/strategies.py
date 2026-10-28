"""Synthetic MoE routing distributions with controllable expert-load skew.

All sampling runs on the GPU without host syncs, so it is safe inside CUDA
graph capture. Framework-specific glue lives in the plugin modules.
"""

import math

import torch


def balanced_topk_ids(num_tokens: int, num_experts: int, top_k: int,
                      device: torch.device) -> torch.Tensor:
    """Every expert receives the same number of (token, slot) assignments.

    Token i takes experts (i*top_k + j + offset) % E for j in [0, top_k), which
    are distinct within a token and cover all experts evenly. The random
    offset keeps small batches (e.g. decode) from always hitting experts 0..k.
    """
    offset = torch.randint(0, num_experts, (1,), device=device)
    tok = torch.arange(num_tokens, device=device).unsqueeze(1) * top_k
    slot = torch.arange(top_k, device=device).unsqueeze(0)
    return (tok + slot + offset) % num_experts


class ZipfSampler:
    """Top-k without replacement from a Zipf(alpha) popularity distribution.

    Expert popularity p_r ~ r^-alpha over ranks r = 1..E. Each MoE layer gets
    its own fixed random permutation of ranks to expert ids, so hot experts
    land on different EP ranks in different layers (as in real models).
    Sampling uses Gumbel-top-k, which is equivalent to drawing top_k experts
    one at a time without replacement with probability proportional to p.
    """

    def __init__(self, alpha: float, seed: int = 1234):
        self.alpha = alpha
        self.seed = seed
        self._log_p: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def log_p(self, layer_id: int, num_experts: int,
              device: torch.device) -> torch.Tensor:
        key = (layer_id, num_experts, device)
        if key not in self._log_p:
            ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
            log_p_rank = -self.alpha * torch.log(ranks)
            log_p_rank -= torch.logsumexp(log_p_rank, dim=0)
            gen = torch.Generator().manual_seed(self.seed + layer_id)
            perm = torch.randperm(num_experts, generator=gen)
            log_p = torch.empty(num_experts, dtype=torch.float64)
            log_p[perm] = log_p_rank  # expert perm[r] has popularity rank r
            self._log_p[key] = log_p.to(device=device, dtype=torch.float32)
        return self._log_p[key]

    def topk_ids(self, num_tokens: int, num_experts: int, top_k: int,
                 layer_id: int, device: torch.device) -> torch.Tensor:
        log_p = self.log_p(layer_id, num_experts, device)
        u = torch.rand(num_tokens, num_experts, device=device)
        gumbel = -torch.log(-torch.log(u.clamp_(1e-10, 1.0 - 1e-7)))
        return torch.topk(log_p + gumbel, top_k, dim=-1).indices


def zipf_rank_share(alpha: float, num_experts: int) -> list[float]:
    """Popularity share of each rank (before top-k saturation), for reports."""
    w = [r ** -alpha for r in range(1, num_experts + 1)]
    s = math.fsum(w)
    return [x / s for x in w]


ZIPF_ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
