"""SGLang general plugin (entry point `sglang.srt.plugins`).

Loaded in every SGLang process. Does nothing unless
  RC_ROUTING_STRATEGY=balanced | zipf_<alpha>
is set, together with SGLang's own benchmark switch
SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1 (slurm/serve_sglang.sh sets both).

SGLang's switch overrides routing inside select_experts, before its
post-processing (EPLB remap, padding mask), through one function; this plugin
replaces that function so the same strategies as the vLLM plugin are used,
with the same per-layer zipf expert permutations. With DP attention and no
all-to-all backend, SGLang routes the gathered token batch on every rank.
"""

import logging
import os

from routing_control.strategies import ZipfSampler, balanced_topk_ids

_registered = False
logger = logging.getLogger("sglang.routing_control")


def register() -> None:
    global _registered
    strategy = os.environ.get("RC_ROUTING_STRATEGY")
    if _registered or not strategy:
        return
    _registered = True
    from sglang.srt.layers.moe import topk

    if strategy == "balanced":
        def make_ids(num_tokens, num_experts, top_k, layer_id, device):
            return balanced_topk_ids(num_tokens, num_experts, top_k, device)
    elif strategy.startswith("zipf_"):
        sampler = ZipfSampler(float(strategy[len("zipf_"):]))
        make_ids = sampler.topk_ids
    else:
        raise ValueError(f"unknown RC_ROUTING_STRATEGY {strategy!r}")

    def _simulate_routing(topk_ids, topk_weights, num_experts, *, layer_id=None,
                          **_):
        num_tokens, top_k = topk_ids.shape
        if num_tokens == 0:
            return
        topk_ids.copy_(make_ids(num_tokens, num_experts, top_k, layer_id or 0,
                                topk_ids.device))
        topk_weights.fill_(1.0 / top_k)

    topk._simulate_balanced_routing = _simulate_routing
    logger.info("routing_control: routing strategy %s", strategy)
