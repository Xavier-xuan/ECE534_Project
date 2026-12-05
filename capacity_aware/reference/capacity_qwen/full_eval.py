"""Teacher-forced full Qwen3 MoE evaluation; imports never download weights."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B"
DEFAULT_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Use a tiny random Qwen3Moe; no download and no quality claim.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=DEFAULT_REVISION, help="HF revision; resolved commit is recorded.")
    p.add_argument("--text-file", type=Path, default=PROJECT_ROOT / "data" / "prompts_zh_en.txt")
    p.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "cache" / "hub")
    p.add_argument("--offload-dir", type=Path, default=PROJECT_ROOT / "cache" / "offload")
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "full_eval.json")
    p.add_argument("--sequence-length", type=int, default=256, help="Prediction targets per independently reset context window.")
    p.add_argument("--windows", type=int, default=8)
    p.add_argument("--warmup-windows", type=int, default=1)
    p.add_argument("--capture-windows", type=int, default=1, help="Separate untimed replay windows for routing statistics; 0 disables.")
    p.add_argument("--methods", nargs="+", choices=("baseline", "td", "ed"), default=["baseline", "td"])
    p.add_argument("--capacity-factors", nargs="+", type=float, default=[0.75, 1.0, 1.25])
    p.add_argument("--normalization", choices=("qwen", "paper"), default="qwen")
    p.add_argument("--gpu-memory", default="10GiB")
    p.add_argument("--cpu-memory", default="30GiB")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--local-files-only", action="store_true")
    return p


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _synchronize(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _policies(methods, factors, normalization="qwen"):
    if normalization == "paper" and "baseline" not in methods:
        yield "paper_reference", math.inf
    for method in dict.fromkeys(methods):
        if method == "baseline":
            yield method, math.inf
            if normalization == "paper":
                yield "paper_reference", math.inf
        else:
            for factor in dict.fromkeys(factors):
                yield method, factor


def _finite_json(value):
    """Keep output strict JSON even when the selected capacity is unbounded."""
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf" if value < 0 else None
    if isinstance(value, dict):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    return value


def _make_windows(ids, length: int, count: int):
    # Adjacent windows overlap one token, so every scored target appears once.
    windows = []
    for start in range(0, min(len(ids) - 1, length * count), length):
        chunk = ids[start : start + length + 1]
        if len(chunk) > 1:
            windows.append(chunk)
    if not windows:
        raise ValueError("The text file must contain at least two tokens.")
    return windows


def _load(args, torch):
    import transformers

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("This adapter requires transformers==4.57.1; install the project requirements.")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(args.seed)
    if args.smoke:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        config = Qwen3MoeConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            moe_intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_experts=8, num_experts_per_tok=2, max_position_embeddings=128,
            norm_topk_prob=True, use_cache=False,
        )
        config._attn_implementation = "sdpa"
        model = Qwen3MoeForCausalLM(config).to(device).eval()
        # Small defaults keep an implementation smoke check quick on either CPU or GPU.
        length, count = min(args.sequence_length, 32), min(args.windows, 2)
        ids = torch.randint(0, config.vocab_size, (length * count + 1,)).tolist()
        source = {"kind": "random_initialization", "model": "tiny Qwen3MoeForCausalLM", "revision": None,
                  "pretrained": False, "quality_claim": False, "text_source": "seeded random token IDs"}
        return model, device, _make_windows(ids, length, count), source

    if not torch.cuda.is_available():
        raise RuntimeError("Full-model defaults require CUDA. Use --smoke for a CPU implementation check.")
    if not args.text_file.is_file():
        raise FileNotFoundError(f"UTF-8 evaluation text is required: {args.text_file}")
    from huggingface_hub import model_info

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.offload_dir.mkdir(parents=True, exist_ok=True)
    if args.local_files_only:
        # A commit hash is reproducible offline; branch names cannot be resolved offline here.
        if len(args.revision) != 40 or any(c not in "0123456789abcdefABCDEF" for c in args.revision):
            raise ValueError("--local-files-only requires an exact 40-character commit SHA for --revision.")
        revision = args.revision
    else:
        revision = model_info(args.model, revision=args.revision).sha
    common = dict(revision=revision, cache_dir=str(args.cache_dir), local_files_only=args.local_files_only)
    config = AutoConfig.from_pretrained(args.model, **common)
    if config.model_type != "qwen3_moe":
        raise ValueError(f"Expected genuine qwen3_moe architecture, got {config.model_type!r}.")
    text_bytes = args.text_file.read_bytes()
    text = text_bytes.decode("utf-8-sig")
    tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
    ids = tokenizer.encode(text, add_special_tokens=False)
    windows = _make_windows(ids, args.sequence_length, args.windows)
    print(f"Loading {args.model}@{revision}; original BF16 checkpoint is approximately 61 GB.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **common, config=config, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
        offload_folder=str(args.offload_dir), offload_state_dict=True,
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    ).eval()
    device = torch.device("cuda:0")
    source = {
        "kind": "pretrained_full_model", "model": args.model, "revision": revision,
        "requested_revision": args.revision, "pretrained": True,
        "quality_claim": "NLL on the specified local text only; not a benchmark-accuracy claim",
        "text_file": str(args.text_file.resolve()), "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "tokenizer_total_tokens": len(ids), "device_map": getattr(model, "hf_device_map", {}),
    }
    return model, device, windows, source


def _routing_summary(records):
    """Retain exact per-call statistics; aggregate count fields when present."""
    out = {"layer_calls": len(records), "distinct_layers": len({r.get("layer") for r in records}), "records": records}
    # Fields from summarize_plan. Unknown fields remain available in the records.
    count_keys = ("num_tokens", "candidate_routes", "kept_routes", "dropped_candidate_routes",
                  "original_topk_routes", "original_topk_kept_routes", "original_topk_dropped_routes",
                  "added_routes", "zero_expert_tokens")
    totals = {}
    for key in count_keys:
        values = [r[key] for r in records if isinstance(r.get(key), (int, float))]
        if values:
            totals[key] = sum(values)
    out["totals"] = totals
    if totals.get("candidate_routes", 0):
        out["candidate_drop_fraction"] = totals.get("dropped_candidate_routes", 0) / totals["candidate_routes"]
    if totals.get("original_topk_routes", 0):
        out["original_topk_drop_fraction"] = totals.get("original_topk_dropped_routes", 0) / totals["original_topk_routes"]
    if totals.get("num_tokens", 0):
        out["zero_expert_fraction"] = totals.get("zero_expert_tokens", 0) / totals["num_tokens"]
        out["mean_experts_per_token"] = totals.get("kept_routes", 0) / totals["num_tokens"]
    return out


def evaluate(args) -> dict:
    if args.sequence_length < 1 or args.windows < 1 or args.warmup_windows < 0 or args.capture_windows < 0:
        raise ValueError("sequence-length/windows must be positive; warmup/capture-windows must be nonnegative.")
    if any(math.isnan(f) or f < 0 for f in args.capacity_factors):
        raise ValueError("capacity-factors must be nonnegative numbers (inf is supported).")
    import torch
    import torch.nn.functional as F
    from .adapter import CapacityController

    model, device, windows, source = _load(args, torch)
    source["baseline_scaling"] = "Native baseline uses original Qwen top-k normalization; paper_reference uses uncapped TD with raw softmax weights. Neither reference drops routes."
    controller = CapacityController(capture=False)
    installed = controller.install(model)
    if not installed:
        raise RuntimeError("No Qwen3 MoE blocks were found in the selected model.")
    inputs = [(torch.tensor([chunk[:-1]], dtype=torch.long, device=device),
               torch.tensor([chunk[1:]], dtype=torch.long, device=device)) for chunk in windows]
    report = {
        "schema_version": 1, "source": source,
        "environment": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                        "torch_cuda": torch.version.cuda, "transformers": _version("transformers"),
                        "accelerate": _version("accelerate"), "device": str(device)},
        "evaluation": {"seed": args.seed, "window_lengths": [len(x) - 1 for x in windows],
                       "context_reset_between_windows": True, "teacher_forcing": True,
                       "parameter_dtype": str(next(model.parameters()).dtype),
                       "normalization": args.normalization, "installed_moe_blocks": installed,
                       "warmup_windows_per_policy": args.warmup_windows,
                       "capture_windows_per_policy": min(args.capture_windows, len(inputs)),
                       "timing_scope": "Sum of synchronized model.forward wall times, including CPU/disk offload; excludes tokenization, loss calculation, warmup and separate routing replay."},
        "limitations": [
            "Single-GPU sequential expert execution is not expert-parallel inference; these times cannot reproduce multi-GPU straggler speedup.",
            "CPU/disk dispatch and Python routing overhead are included in full-model wall time.",
            "The bundled short local text is a functionality example, not WikiText/C4/MMLU evaluation.",
            "Expanded Drop with all experts local is a single-device algorithm adaptation; its candidate set differs from distributed expert-local layouts.",
        ], "results": [],
    }
    if args.smoke:
        report["limitations"].insert(0, "SMOKE ONLY: randomly initialized tiny Qwen3Moe; all numerical outputs verify execution, not pretrained model quality.")
    if args.normalization == "paper":
        report["limitations"].append("Paper normalization uses raw softmax probabilities while baseline stays native Qwen top-k normalized; compare nll_delta_vs_mode_reference to isolate capacity changes from weight scaling.")
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        report["environment"].update(gpu=torch.cuda.get_device_name(device), gpu_total_bytes=total, gpu_free_bytes_before_eval=free)
    try:
        with torch.inference_mode():
            for method, factor in _policies(args.methods, args.capacity_factors, args.normalization):
                controller_policy = "td" if method == "paper_reference" else method
                controller.set_policy(controller_policy, factor, args.normalization)
                controller.capture = False
                controller.records.clear()
                for index in range(args.warmup_windows):
                    model(input_ids=inputs[index % len(inputs)][0], use_cache=False)
                _synchronize(torch, device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                nll_sum, num_tokens, elapsed = 0.0, 0, 0.0
                forward_times = []
                for input_ids, targets in inputs:
                    _synchronize(torch, device)
                    start = time.perf_counter()
                    output = model(input_ids=input_ids, use_cache=False)
                    _synchronize(torch, device)
                    seconds = time.perf_counter() - start
                    elapsed += seconds
                    forward_times.append(seconds)
                    # Loss is computed outside the model-forward timer and weighted by targets.
                    logits = output.logits
                    loss_sum = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                               targets.to(logits.device).reshape(-1), reduction="sum")
                    nll_sum += loss_sum.item()
                    num_tokens += targets.numel()
                    del output, logits, loss_sum
                mean_nll = nll_sum / num_tokens
                if not math.isfinite(mean_nll):
                    raise RuntimeError(f"Non-finite NLL for {method}, capacity_factor={factor}; inspect numerical stability.")
                row = {"method": method, "capacity_factor": factor,
                       "controller_policy": controller_policy,
                       "normalization": args.normalization if method != "baseline" else "native_qwen",
                       "target_tokens": num_tokens, "nll_sum": nll_sum, "nll": mean_nll,
                       "perplexity": math.exp(mean_nll) if mean_nll < 709 else math.inf,
                       "forward_wall_seconds": elapsed, "forward_seconds_per_window": forward_times,
                       "target_tokens_per_forward_second": num_tokens / elapsed}
                if device.type == "cuda":
                    row.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                               peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
                # Capture runs are deliberately separate from the measured forward passes.
                controller.capture = True
                controller.records.clear()
                capture_start = time.perf_counter()
                for input_ids, _ in inputs[:args.capture_windows]:
                    model(input_ids=input_ids, use_cache=False)
                _synchronize(torch, device)
                row["routing_replay_wall_seconds"] = time.perf_counter() - capture_start
                row["routing"] = _routing_summary(list(controller.records))
                controller.capture = False
                report["results"].append(row)
                print(f"{method:8s} gamma={factor:g} targets={num_tokens} NLL={mean_nll:.6f} "
                      f"PPL={row['perplexity']:.4f} forward={elapsed:.3f}s", flush=True)
    finally:
        controller.remove()
    baselines = [row for row in report["results"] if row["method"] == "baseline"]
    if baselines:
        baseline = baselines[0]
        for row in report["results"]:
            row["nll_delta_vs_baseline"] = row["nll"] - baseline["nll"]
            row["nll_delta_vs_native"] = row["nll"] - baseline["nll"]
            row["wall_ratio_vs_baseline"] = baseline["forward_wall_seconds"] / row["forward_wall_seconds"]
    reference_name = "paper_reference" if args.normalization == "paper" else "baseline"
    references = [row for row in report["results"] if row["method"] == reference_name]
    report["evaluation"]["mode_reference"] = reference_name if references else None
    if references:
        reference = references[0]
        for row in report["results"]:
            row["nll_delta_vs_mode_reference"] = row["nll"] - reference["nll"]
            row["wall_ratio_vs_mode_reference"] = reference["forward_wall_seconds"] / row["forward_wall_seconds"]
    return _finite_json(report)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved: {args.output.resolve()}", flush=True)
        return 0
    except (ImportError, RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
