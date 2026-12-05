"""Benchmark a genuine pretrained first Qwen3 MoE layer on real text inputs."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeRotaryEmbedding

from . import MODEL_ID, MODEL_REVISION, PAPER_VERSION
from .download import download
from .routing import build_plan, execute_plan, summarize_plan
from .range_download import SHARD_SHA256


def load_first_layer(snapshot, device, dtype):
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        layer = Qwen3MoeDecoderLayer(config, layer_idx=0)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    wanted = {key: shard for key, shard in index["weight_map"].items()
              if key.startswith("model.layers.0.") or key == "model.embed_tokens.weight"}
    state, embedding = {}, None
    for shard in sorted(set(wanted.values())):
        with safe_open(snapshot / shard, framework="pt", device="cpu") as reader:
            for key, file in wanted.items():
                if file != shard:
                    continue
                tensor = reader.get_tensor(key)
                if key == "model.embed_tokens.weight":
                    embedding = torch.nn.Embedding.from_pretrained(tensor, freeze=True)
                else:
                    state[key.removeprefix("model.layers.0.")] = tensor
    layer.load_state_dict(state, strict=True, assign=True)
    del state
    return config, layer.to(device=device, dtype=dtype).eval(), embedding.to(device=device, dtype=dtype).eval()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(device)
    samples = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        fn()
        sync(device)
        samples.append((time.perf_counter() - start) * 1000)
    return {"median_ms": statistics.median(samples), "min_ms": min(samples),
            "mean_ms": statistics.mean(samples), "samples_ms": samples}


def relative_error(value, reference):
    return float((value.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12))


@torch.inference_mode()
def run(args):
    if importlib.metadata.version("transformers") != "4.57.1":
        raise RuntimeError("This adapter requires transformers==4.57.1")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the supported CUDA torch build or --device cpu.")
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    snapshot = download(args.cache_dir, args.revision, local_files_only=args.local_files_only)
    config, layer, embedding = load_first_layer(snapshot, device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    source = Path(args.text_file).read_bytes()
    corpus = source.decode("utf-8")
    tokens = tokenizer(corpus, add_special_tokens=False)["input_ids"]
    if not tokens:
        raise ValueError("Text file has no tokens")
    results = []
    for token_count in args.tokens:
        ids = (tokens * ((token_count + len(tokens) - 1) // len(tokens)))[:token_count]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        hidden = embedding(input_ids)
        positions = torch.arange(token_count, device=device)[None, :]
        rotary = Qwen3MoeRotaryEmbedding(config=config, device=device)
        position_embeddings = rotary(hidden, positions)
        # Explicit causal mask makes the isolated attention identical to prefill semantics.
        causal_mask = torch.full((token_count, token_count), torch.finfo(dtype).min, device=device, dtype=dtype)
        causal_mask = torch.triu(causal_mask, diagonal=1)[None, None, :, :]
        attention, _ = layer.self_attn(layer.input_layernorm(hidden), position_embeddings=position_embeddings,
                                      attention_mask=causal_mask, position_ids=positions)
        mlp_input = layer.post_attention_layernorm(hidden + attention)
        block = layer.mlp
        original_output, logits = block(mlp_input)
        original_logits = block.gate(mlp_input.reshape(-1, config.hidden_size))
        torch.testing.assert_close(logits, original_logits)
        flat = mlp_input.reshape(-1, config.hidden_size)

        def custom(method, gamma):
            scores = block.gate(flat)
            plan = build_plan(scores, config.num_experts_per_tok, method=method,
                              capacity_factor=gamma, normalization=args.normalization)
            return execute_plan(block, mlp_input, plan)

        mode_baseline = custom("baseline", 1.0)
        parity_error = relative_error(mode_baseline, original_output)
        if args.normalization == "qwen" and parity_error > 0.02:
            raise AssertionError(f"Uncapped adapter differs from original Qwen: relative error {parity_error}")
        # Statistics and output error run outside all measured intervals.
        baseline_plan = build_plan(original_logits, config.num_experts_per_tok, method="baseline",
                                   normalization=args.normalization)
        baseline_stats = summarize_plan(baseline_plan)
        native_stats = summarize_plan(build_plan(original_logits, config.num_experts_per_tok,
                                                method="baseline", normalization="qwen"))
        native_time = measure(lambda: block(mlp_input), device, args.warmup, args.repeats)
        reference_time = measure(lambda: custom("baseline", 1.0), device, args.warmup, args.repeats)
        rows = []
        for backend, timing in [("transformers_original", native_time), ("reference", reference_time)]:
            rows.append({"method": "baseline", "backend": backend, "capacity_factor": None,
                         "stats": native_stats if backend == "transformers_original" else baseline_stats, "timing": timing,
                         "relative_l2_vs_qwen": 0.0 if backend == "transformers_original" else parity_error,
                         "relative_l2_vs_mode_baseline": relative_error(original_output, mode_baseline) if backend == "transformers_original" else 0.0})
        baseline_load = baseline_plan.kept_mask.sum(0).max().item()
        for method in args.methods:
            for gamma in args.gammas:
                plan = build_plan(original_logits, config.num_experts_per_tok, method=method,
                                  capacity_factor=gamma, normalization=args.normalization)
                value = execute_plan(block, mlp_input, plan)
                stats = summarize_plan(plan)
                constrained_load = plan.kept_mask.sum(0).max().item()
                timing = measure(lambda: custom(method, gamma), device, args.warmup, args.repeats)
                row = {"method": method, "backend": "reference", "capacity_factor": gamma,
                       "capacity": plan.capacity, "stats": stats, "timing": timing,
                       "relative_l2_vs_qwen": relative_error(value, original_output),
                       "relative_l2_vs_mode_baseline": relative_error(value, mode_baseline),
                       "max_expert_load_ratio_proxy": baseline_load / constrained_load if constrained_load else None,
                       "measured_speedup_vs_original": native_time["median_ms"] / timing["median_ms"],
                       "measured_speedup_vs_reference": reference_time["median_ms"] / timing["median_ms"]}
                rows.append(row)
                print(f"T={token_count} {method} gamma={gamma} C={plan.capacity}: "
                      f"{timing['median_ms']:.3f} ms; output error={row['relative_l2_vs_qwen']:.4f}", flush=True)
        results.append({"tokens": token_count, "batch_size": 1, "rows": rows})
    metadata = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "paper": PAPER_VERSION,
                "model": MODEL_ID, "revision": snapshot.name, "requested_revision": args.revision,
                "first_shard_verified_sha256": SHARD_SHA256 if args.revision == MODEL_REVISION else None,
                "experiment": "pretrained_first_layer_real_text_prefill", "seed": args.seed,
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "dtype": str(dtype), "python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "transformers": importlib.metadata.version("transformers"),
                "normalization": args.normalization, "local_experts": "all_128_single_physical_GPU",
                "text_file": str(Path(args.text_file).resolve()), "text_sha256": hashlib.sha256(source).hexdigest(),
                "source_tokens": len(tokens), "input_policy": "repeat_corpus_then_truncate_packed_no_padding",
                "warmup": args.warmup, "repeats": args.repeats,
                "limitations": ["Only pretrained first decoder layer; no full-model perplexity or accuracy conclusion.",
                                "One GPU, sequential expert loop; no expert-parallel all-to-all or device stragglers.",
                                "Max expert load ratio is a proxy, not measured distributed speedup.",
                                "Timing covers router and sparse MLP; embedding and attention input preparation excluded.",
                                "Qwen mode divides by original top-k sum before drop; paper mode uses raw softmax.",
                                "Single-GPU ED includes all experts and may keep more than k experts per token."]}
    if device.type == "cuda":
        metadata["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    report = {"metadata": metadata, "results": results}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {output.resolve()}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="cache/hub")
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text-file", default="data/prompts_zh_en.txt")
    parser.add_argument("--tokens", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--gammas", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--methods", nargs="+", choices=["td", "ed"], default=["td", "ed"])
    parser.add_argument("--normalization", choices=["qwen", "paper"], default="qwen")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="results/layer_benchmark.json")
    args = parser.parse_args()
    if min(args.tokens) < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("tokens and repeats must be positive; warmup must be nonnegative")
    if any(not math.isfinite(gamma) or gamma < 0 for gamma in args.gammas):
        parser.error("gammas must be finite nonnegative numbers; an uncapped reference is always included")
    run(args)


if __name__ == "__main__":
    main()
