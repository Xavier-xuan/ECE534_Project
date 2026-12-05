"""Load replicated dense weights and only owned experts from local safetensors.

No model download, device_map, CPU offload, or full expert replica is used.
Remote experts are removed while their parameters are still meta tensors.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeRotaryEmbedding

from .expert_parallel import ExpertParallelMoE, shard_expert_ids


def require_version():
    if importlib.metadata.version("transformers") != "4.57.1":
        raise RuntimeError("Expert-parallel implementation requires transformers==4.57.1")


def replace_moe_blocks(model, rank, world_size):
    targets = [(name, block) for name, block in model.named_modules()
               if block.__class__.__name__ == "Qwen3MoeSparseMoeBlock"]
    if not targets:
        raise ValueError("No supported Qwen3 MoE block found")
    for name, block in targets:
        if not block.norm_topk_prob:
            raise ValueError("Expected Qwen3 norm_topk_prob=True")
        owned = shard_expert_ids(len(block.experts), rank, world_size)
        replacement = ExpertParallelMoE(block.gate, {i: block.experts[i] for i in owned},
                                        len(block.experts), block.top_k, rank, world_size)
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, replacement)
    return len(targets)


def load_owned_weights(model, snapshot, device, dtype):
    """Stream one tensor at a time; state names retain global expert IDs."""
    index_path = Path(snapshot) / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    mapping = index["weight_map"]
    wanted = dict(model.named_parameters())
    missing = sorted(set(wanted) - mapping.keys())
    if missing:
        raise ValueError(f"Checkpoint lacks required tensors: {missing[:5]}")
    shard_keys = {}
    root = Path(snapshot).resolve()
    for name in wanted:
        shard = mapping[name]
        # The hub cache uses legitimate symlinks to a sibling blob directory.
        # Validate the index path lexically, not the resolved symlink target.
        if Path(shard).name != shard or '/' in shard or '\\' in shard:
            raise ValueError(f"Expected a shard basename, got {shard!r}")
        shard_keys.setdefault(shard, []).append(name)
    for shard in sorted(shard_keys):
        path = root / shard
        if not path.is_file():
            raise FileNotFoundError(f"Missing shard {path}; prepare the checkpoint before sbatch")
        with safe_open(path, framework="pt", device="cpu") as reader:
            for name in shard_keys[shard]:
                tensor = reader.get_tensor(name)
                if tuple(tensor.shape) != tuple(wanted[name].shape):
                    raise ValueError(f"Checkpoint shape mismatch for {name}")
                parent_name, _, leaf = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                setattr(parent, leaf, torch.nn.Parameter(tensor.to(device=device, dtype=dtype), requires_grad=False))
                del tensor
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("Unmaterialized parameters remain after sharded loading")
    # Nonpersistent rotary buffers are initialized on CPU, then moved here.
    model.to(device=device).eval()
    for module in model.modules():
        if isinstance(getattr(module, "original_inv_freq", None), torch.Tensor):
            module.original_inv_freq = module.original_inv_freq.to(device=device)
    return {"checkpoint_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
            "loaded_parameter_count_per_rank": sum(p.numel() for p in model.parameters()),
            "loaded_parameter_bytes_per_rank": sum(p.numel() * p.element_size() for p in model.parameters()),
            "loaded_shards": sorted(shard_keys)}


class FirstLayer(torch.nn.Module):
    """Keep checkpoint key names and prepare genuine first-layer MLP input."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = torch.nn.ModuleList([Qwen3MoeDecoderLayer(config, layer_idx=0)])

    def prepare(self, input_ids):
        layer = self.model.layers[0]
        hidden = self.model.embed_tokens(input_ids)
        length = input_ids.shape[1]
        positions = torch.arange(length, device=hidden.device)[None, :]
        rotary = Qwen3MoeRotaryEmbedding(config=self.config, device=hidden.device)
        mask = torch.triu(torch.full((length, length), torch.finfo(hidden.dtype).min,
                                    dtype=hidden.dtype, device=hidden.device), diagonal=1)[None, None]
        attention, _ = layer.self_attn(layer.input_layernorm(hidden), position_embeddings=rotary(hidden, positions),
                                      attention_mask=mask, position_ids=positions)
        return layer.post_attention_layernorm(hidden + attention)

    def forward(self, hidden):
        return self.model.layers[0].mlp(hidden)[0]


def load_model(scope, snapshot, rank, world_size, device, dtype, smoke=False, seed=2026):
    require_version()
    torch.manual_seed(seed)
    if smoke:
        config = Qwen3MoeConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                               moe_intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                               num_key_value_heads=2, head_dim=16, num_experts=math.lcm(8, world_size), num_experts_per_tok=2,
                               norm_topk_prob=True, use_cache=False, max_position_embeddings=16384)
    else:
        if snapshot is None:
            raise ValueError("--snapshot is required unless --smoke is used")
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        if config.model_type != "qwen3_moe":
            raise ValueError("Expected a genuine qwen3_moe checkpoint")
        if config.tie_word_embeddings:
            raise ValueError("This streaming loader expects untied Qwen3 embedding and lm_head weights")
    config._attn_implementation = "sdpa"
    config.use_cache = False
    shard_expert_ids(config.num_experts, rank, world_size)
    if smoke:
        model = FirstLayer(config) if scope == "layer" else Qwen3MoeForCausalLM(config)
        # All tiny dense/reference parameters use the same seed on every rank.
        replace_moe_blocks(model, rank, world_size)
        # Keep rotary frequencies FP32 like HF from_pretrained(torch_dtype=...).
        # Casting the whole module to BF16 would also round these buffers.
        for parameter in model.parameters():
            parameter.data = parameter.data.to(device=device, dtype=dtype)
        model.to(device=device).eval()
        for module in model.modules():
            if isinstance(getattr(module, "original_inv_freq", None), torch.Tensor):
                module.original_inv_freq = module.original_inv_freq.to(device=device)
        info = {"pretrained": False, "revision": None, "quality_claim": False}
    else:
        with init_empty_weights():
            model = FirstLayer(config) if scope == "layer" else Qwen3MoeForCausalLM(config)
            replace_moe_blocks(model, rank, world_size)
        info = load_owned_weights(model, snapshot, device, dtype)
        name = Path(snapshot).name
        info.update(pretrained=True, revision=name if re.fullmatch(r"[0-9a-fA-F]{40}", name) else None,
                    snapshot=str(Path(snapshot).resolve()),
                    config_sha256=hashlib.sha256((Path(snapshot) / "config.json").read_bytes()).hexdigest(),
                    quality_claim=False)
    info.update(model_type=config.model_type, hidden_size=config.hidden_size,
                config_origin=getattr(config, "_name_or_path", ""),
                num_experts=config.num_experts, top_k=config.num_experts_per_tok,
                num_layers=1 if scope == "layer" else config.num_hidden_layers,
                owned_expert_ids=list(shard_expert_ids(config.num_experts, rank, world_size)))
    return model, config, info


def ep_modules(model):
    return [(name, module) for name, module in model.named_modules() if isinstance(module, ExpertParallelMoE)]


@contextmanager
def packed_source_counts(model, counts):
    """Install the current batch's host split sizes before warmup/timing."""
    from .expert_parallel import PackedLayout
    counts = tuple(counts)
    packed = [module for _, module in ep_modules(model) if module.method == "ed_global_packed"]
    previous = [module.packed_layout for module in packed]
    layouts = {}
    try:
        for module in packed:
            key = (module.rank, module.world_size, module.num_experts, module.top_k, module.capacity_factor)
            if key not in layouts:
                layouts[key] = PackedLayout.make(counts, module)
            module.packed_layout = layouts[key]
        yield
    finally:
        for module, layout in zip(packed, previous, strict=True):
            module.packed_layout = layout


@contextmanager
def active_moe_tokens(model, token_indices):
    """Exclude padding from every source-local MoE route for this context.

    ``token_indices`` contains the unique increasing flattened [batch, sequence]
    positions of real tokens, on the same device as hidden states. Build it once
    from ``attention_mask.reshape(-1).nonzero().flatten()``. ``None`` temporarily
    restores the original all-token behavior. An empty tensor means this source
    has no tokens, while still servicing other ranks' expert traffic.

    The context validates values once, not once per layer. It can wrap several
    warmup/timed forwards of the same prepared batch to keep validation out of
    the measured section. It does not alter attention masking or position IDs;
    callers must still supply those to the full model for independent prompts.
    """
    if token_indices is None:
        extent = None
    else:
        if not isinstance(token_indices, torch.Tensor) or token_indices.ndim != 1 or token_indices.dtype != torch.long:
            raise ValueError("active token indices must be a one-dimensional torch.long tensor")
        if token_indices.numel():
            if int(token_indices[0].item()) < 0 or bool((token_indices[1:] <= token_indices[:-1]).any().item()):
                raise ValueError("active token indices must be nonnegative, unique and increasing")
            extent = int(token_indices[-1].item()) + 1
        else:
            extent = 0
    modules = [module for _, module in ep_modules(model)]
    previous = [(module.active_token_indices, module.active_token_extent) for module in modules]
    try:
        for module in modules:
            module.active_token_indices = token_indices
            module.active_token_extent = extent
        yield
    finally:
        for module, (indices, old_extent) in zip(modules, previous, strict=True):
            module.active_token_indices = indices
            module.active_token_extent = old_extent


def set_policy(model, method, gamma, normalization, capture=False):
    for _, module in ep_modules(model):
        module.set_policy(method, gamma, normalization)
        module.capture = capture
        module.records.clear()


def collect_records(model):
    return [{"layer": name, **record} for name, module in ep_modules(model) for record in module.records]
