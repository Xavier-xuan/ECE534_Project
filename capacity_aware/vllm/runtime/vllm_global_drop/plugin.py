"""vLLM general plug-in entry point. Model import is deferred to the worker."""
import os
from importlib.metadata import version


def register():
    policy = os.environ.get("QWEN_ED_POLICY", "native")
    if policy in {"native", "native_k4", "native_k2"}:
        return
    if policy not in {"final_ed", "top4_ed", "top4_final_ed", "td", "local_ed", "global_ed", "striped_ed", "fast_ed", "fast_exec_ed",
                      "fast_route_ed", "fast_local_ed", "tile_ed", "tile_anchor_ed", "rank_ed", "rank_local_ed"}:
        raise ValueError(f"Unknown QWEN_ED_POLICY {policy!r}")
    installed = version("vllm").split("+", 1)[0]
    if installed != "0.11.0":
        raise RuntimeError(f"The experimental plug-in requires vLLM 0.11.0, found {installed}")

    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Qwen3MoeForCausalLM", "vllm_global_drop.model:CapacityQwen3MoeForCausalLM")
