"""vLLM general plugin (entry point `vllm.general_plugins`).

Loaded in every vLLM process. Does nothing visible unless one of these is set:
  VLLM_MOE_ROUTING_SIMULATION_STRATEGY=balanced | zipf_<alpha>
      vLLM's own switch for simulated routing; this plugin registers the
      strategies. Leave it unset for the model's natural routing.
  RC_RECORD=1
      Record per-step, per-layer expert token counts. Controlled through the
      dev endpoint POST /collective_rpc (needs VLLM_SERVER_DEV_MODE=1) with
      method rc_start / rc_stop / rc_dump(path). RC_RECORD_MAX_STEPS sets the
      buffer length (default 4096 steps).
  MOE_CWH_POLICY / MOE_GED_GAMMA
      Cold-to-warm replication and capacity-aware (GED) routing, see
      routing_control/combined.py.

The recorder hooks the modular kernel's prepare step, which returns the
topk_ids all-gathered across DP ranks, so every rank records the global load
of each step and a single rank's dump is enough.
"""

import os
from functools import wraps

import torch

from routing_control.recorder import ExpertLoadRecorder
from routing_control.strategies import (ZIPF_ALPHAS, ZipfSampler,
                                        balanced_topk_ids)

_registered = False
_recorder: ExpertLoadRecorder | None = None


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True
    _register_strategies()
    from routing_control.combined import patch_weight_loading
    patch_weight_loading()
    _patch_load_model()
    if os.environ.get("RC_RECORD", "0") == "1":
        _patch_prepare()
        _add_worker_methods()


# ---------------------------------------------------------------- strategies

def _register_strategies() -> None:
    from vllm.model_executor.layers.fused_moe.router import (
        routing_simulator_router as sim)

    class LayerAwareStrategy(sim.RoutingStrategy):
        """Strategy whose routing may depend on the MoE layer index."""

        def route_tokens(self, hidden_states, router_logits, top_k,
                         indices_type=None):
            return self.route(hidden_states, router_logits, top_k,
                              indices_type, layer_id=0)

        def route(self, hidden_states, router_logits, top_k, indices_type,
                  layer_id):
            num_tokens = hidden_states.shape[0]
            num_experts = router_logits.shape[-1]
            device = hidden_states.device
            ids = self.topk_ids(num_tokens, num_experts, top_k, layer_id,
                                device)
            pad = _padding_mask(num_tokens)
            if pad is not None:  # match natural routing: padding rows -> -1
                ids = torch.where(pad.unsqueeze(1), -1, ids)
            weights = torch.full((num_tokens, top_k), 1.0 / top_k,
                                 dtype=torch.float32, device=device)
            return weights, ids.to(indices_type or torch.long)

    class Balanced(LayerAwareStrategy):
        def topk_ids(self, num_tokens, num_experts, top_k, layer_id, device):
            return balanced_topk_ids(num_tokens, num_experts, top_k, device)

    class Zipf(LayerAwareStrategy):
        def __init__(self, alpha):
            self.sampler = ZipfSampler(alpha)

        def topk_ids(self, num_tokens, num_experts, top_k, layer_id, device):
            return self.sampler.topk_ids(num_tokens, num_experts, top_k,
                                         layer_id, device)

    sim.RoutingSimulator.register_strategy("balanced", Balanced())
    for a in ZIPF_ALPHAS:
        sim.RoutingSimulator.register_strategy(f"zipf_{a}", Zipf(a))

    orig = sim.RoutingSimulatorRouter._compute_routing

    @wraps(orig)
    def _compute_routing(self, hidden_states, router_logits, indices_type,
                         *, input_ids=None):
        import vllm.envs as envs
        strategy = sim.RoutingSimulator._routing_strategies.get(
            envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY)
        if isinstance(strategy, LayerAwareStrategy):
            return strategy.route(hidden_states, router_logits, self.top_k,
                                  indices_type,
                                  getattr(self, "_rc_layer_id", 0))
        return orig(self, hidden_states, router_logits, indices_type,
                    input_ids=input_ids)

    sim.RoutingSimulatorRouter._compute_routing = _compute_routing


def _padding_mask(num_tokens: int):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        _get_padding_mask)
    return _get_padding_mask(num_tokens)


# ---------------------------------------------------------- post-load hooks

def _patch_load_model() -> None:
    # vLLM 0.32 picks one of two runners (vllm_config.use_v2_model_runner);
    # Qwen3-MoE on A100 uses V2 (vllm/v1/worker/gpu/model_runner.py).
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as RunnerV2
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner as RunnerV1

    for cls in (RunnerV1, RunnerV2):
        orig = cls.load_model

        def load_model(self, *args, _orig=orig, **kwargs):
            out = _orig(self, *args, **kwargs)
            _tag_moe_layers(self, self.get_model())
            return out

        cls.load_model = wraps(orig)(load_model)


def _tag_moe_layers(model_runner, model: torch.nn.Module) -> None:
    """Give each router / kernel its layer id; build the recorder if asked."""
    global _recorder
    from vllm.logger import init_logger
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernelModularImpl)
    logger = init_logger("vllm.routing_control")  # inherit vLLM log handler

    runners = [m for m in model.modules() if isinstance(m, MoERunner)]
    if not runners:
        return
    if os.environ.get("MOE_CWH_EXPERIMENT") == "1":
        from routing_control.cwh_capture import configure_cwh_experiment
        configure_cwh_experiment(model_runner, runners)
    from routing_control.combined import install
    install(model, logger)
    num_experts = 0
    num_kernels = 0
    for m in runners:
        m.router._rc_layer_id = m.layer_id
        num_experts = max(num_experts, m.router.global_num_experts)
        impl = getattr(getattr(m._quant_method, "moe_kernel", None), "impl",
                       None)
        if isinstance(impl, FusedMoEKernelModularImpl):
            impl._rc_layer_id = m.layer_id
            num_kernels += 1

    if os.environ.get("RC_RECORD", "0") == "1":
        num_layers = max(m.layer_id for m in runners) + 1
        max_steps = int(os.environ.get("RC_RECORD_MAX_STEPS", "4096"))
        device = next(model.parameters()).device
        _recorder = ExpertLoadRecorder(num_layers, num_experts, max_steps,
                                       device)
        logger.info("routing_control: recorder on %d/%d MoE layers, E=%d, "
                    "max_steps=%d", num_kernels, len(runners), num_experts,
                    max_steps)
        if num_kernels != len(runners):
            logger.warning("routing_control: some MoE layers do not use the "
                           "modular kernel and will not be recorded")


def _patch_prepare() -> None:
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernelModularImpl)

    orig = FusedMoEKernelModularImpl._prepare

    @wraps(orig)
    def _prepare(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        layer_id = getattr(self, "_rc_layer_id", None)
        if _recorder is not None and layer_id is not None:
            _recorder.record(layer_id, out[3])  # gathered topk_ids
        return out

    FusedMoEKernelModularImpl._prepare = _prepare


def _add_worker_methods() -> None:
    from vllm.v1.worker.gpu_worker import Worker

    def rc_start(self):
        _recorder.start()
        return True

    def rc_stop(self):
        _recorder.stop()
        return True

    def rc_dump(self, path):
        """path may contain {rank} (EP rank) to keep per-rank files apart."""
        from vllm.distributed.parallel_state import get_ep_group
        rank = get_ep_group().rank_in_group
        meta = {
            "ep_rank": rank,
            "ep_size": get_ep_group().world_size,
            "strategy": os.environ.get("VLLM_MOE_ROUTING_SIMULATION_STRATEGY",
                                       "") or "natural",
        }
        return _recorder.dump(path.format(rank=rank), meta)

    Worker.rc_start = rc_start
    Worker.rc_stop = rc_stop
    Worker.rc_dump = rc_dump
