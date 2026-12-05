"""Four-rank expert-parallel layer or full-prefill benchmark (torchrun).

Uses source-local capacity and local-only ED expansion. Reports the slowest
rank's elapsed time for each synchronized repetition, never mean-rank latency.
This is an inference experiment, not an autoregressive PPL evaluator.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from . import MODEL_ID, PAPER_VERSION
from .ep_loading import load_model, collect_records, set_policy

ROOT = Path(__file__).resolve().parent.parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("layer", "full"), default="layer")
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--smoke", action="store_true", help="Tiny seeded random model; no pretrained claim")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--expected-world-size", type=int, default=4)
    p.add_argument("--text-file", type=Path, default=ROOT / "data" / "prompts_zh_en.txt")
    p.add_argument("--tokens-per-rank", type=int, nargs="+", default=[1024, 4096])
    p.add_argument("--gammas", type=float, nargs="+", default=[.5, 1, 1.5, 2])
    p.add_argument("--methods", choices=("td", "ed"), nargs="+", default=["td", "ed"])
    p.add_argument("--normalization", choices=("qwen", "paper"), default="qwen")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, default=ROOT / "results" / "ep4.json")
    return p


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gather_objects(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def measure(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repeats):
        sync(device)
        dist.barrier()
        start = time.perf_counter()
        fn()
        sync(device)
        samples.append((time.perf_counter() - start) * 1000)
    memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)} if device.type == "cuda" else None
    # Collect timings after sampling memory; reporting buffers are out of scope.
    all_samples = gather_objects(samples)
    critical = [max(times[i] for times in all_samples) for i in range(repeats)]
    return {"samples_ms": critical, "per_rank_samples_ms": all_samples,
            "median_ms": statistics.median(critical), "min_ms": min(critical),
            "mean_ms": statistics.mean(critical), "per_rank_memory": gather_objects(memory)}


def global_relative_l2(value, reference):
    delta = (value.float() - reference.float()).double()
    ref = reference.double()
    sums = torch.stack((delta.square().sum(), ref.square().sum()))
    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    return float(torch.sqrt(sums[0] / sums[1].clamp_min(1e-24)).item())


def routing_summary(per_rank_records):
    """Keep source and destination views distinct; verify conservation."""
    names = [r["layer"] for r in per_rank_records[0]]
    if any([r["layer"] for r in records] != names for records in per_rank_records):
        raise AssertionError("Ranks captured different layer calls")
    layers = []
    for index, name in enumerate(names):
        records = [rank_records[index] for rank_records in per_rank_records]
        experts = records[0]["num_experts"]
        source_sum = [sum(r["expert_loads"][i] for r in records) for i in range(experts)]
        destination = [0] * experts
        for r in records:
            for expert_id, count in zip(r["local_expert_ids"], r["executed_expert_loads"], strict=True):
                destination[expert_id] = count
        if source_sum != destination:
            raise AssertionError("Executed expert loads do not equal source assignments")
        if sum(r["remote_send_routes"] for r in records) != sum(r["remote_recv_routes"] for r in records):
            raise AssertionError("Remote route send/receive mismatch")
        for r in records:
            if r["added_remote_routes"] != 0:
                raise AssertionError("ED added a cross-GPU route")
            if r["capacity"] is not None and r["max_load"] > r["capacity"]:
                raise AssertionError("Source capacity exceeded")
        cap = sum(r["capacity"] for r in records) if all(r["capacity"] is not None for r in records) else None
        if cap is not None and max(destination) > cap:
            raise AssertionError("Aggregate expert capacity exceeded")
        tokens = sum(r["num_tokens"] for r in records)
        original = sum(r["original_topk_routes"] for r in records)
        kept = sum(destination)
        mean = kept / experts
        per_gpu_work = [sum(r["executed_expert_loads"]) for r in records]
        layers.append({"layer": name, "total_tokens": tokens,
                       "source_capacities": [r["capacity"] for r in records],
                       "aggregate_expert_capacity_bound": cap, "executed_expert_loads": destination,
                       "max_expert_load": max(destination),
                       "cv_expert_load": math.sqrt(sum((v - mean) ** 2 for v in destination) / experts) / mean if mean else 0,
                       "per_gpu_executed_routes": per_gpu_work,
                       "mean_experts_per_token": kept / tokens if tokens else 0,
                       "original_topk_drop_fraction": sum(r["original_topk_dropped_routes"] for r in records) / original if original else 0,
                       "zero_expert_fraction": sum(r["zero_expert_tokens"] for r in records) / tokens if tokens else 0,
                       "remote_routes": sum(r["remote_send_routes"] for r in records),
                       "added_remote_routes": 0,
                       "dispatch_payload_bytes": sum(r["dispatch_payload_bytes"] for r in records),
                       "return_payload_bytes": sum(r["return_payload_bytes"] for r in records),
                       "send_routes_matrix": [r["send_routes_by_rank"] for r in records]})
    return {"layers": layers, "per_rank_records": per_rank_records}


def local_input(args, config, rank, count, tokenizer_ids, device):
    if args.smoke:
        generator = torch.Generator().manual_seed(args.seed + rank * 10007 + count)
        ids = torch.randint(0, config.vocab_size, (count,), generator=generator).tolist()
    else:
        # Consecutive disjoint positions in the repeated corpus are independent
        # sequences per rank; each sequence resets its attention positions.
        start = rank * count
        ids = [tokenizer_ids[i % len(tokenizer_ids)] for i in range(start, start + count)]
    return torch.tensor([ids], dtype=torch.long, device=device)


@torch.no_grad()
def run(args, rank, world_size, device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    error = None
    model = config = source = token_ids = None
    try:
        model, config, source = load_model(args.scope, args.snapshot, rank, world_size, device, dtype,
                                          smoke=args.smoke, seed=args.seed)
        if args.smoke:
            source["input_policy"] = "independent_seeded_random_tokens_per_rank"
        else:
            raw = args.text_file.read_bytes()
            tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
            token_ids = tokenizer(raw.decode("utf-8-sig"), add_special_tokens=False)["input_ids"]
            if not token_ids:
                raise ValueError("Input corpus contains no tokens")
            source.update(text_sha256=hashlib.sha256(raw).hexdigest(), source_tokens=len(token_ids),
                          input_policy="disjoint_positions_in_repeated_corpus; independent_causal_sequences_per_rank")
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = gather_objects(error)
    if any(errors):
        raise RuntimeError("Model/input preparation failed: " + "; ".join(e for e in errors if e))
    sources = gather_objects(source)
    environments = gather_objects({"rank": rank, "hostname": platform.node(), "device": str(device),
                                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                   "torch": torch.__version__, "cuda": torch.version.cuda,
                                   "allocated_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters())})
    report = {"schema_version": 1, "metadata": {
        "experiment": "expert_parallel_prefill", "scope": args.scope, "paper": PAPER_VERSION,
        "model": "local_qwen3_moe_checkpoint" if not args.smoke else "tiny_random_qwen3_moe",
        "intended_model": MODEL_ID, "pretrained": not args.smoke,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "world_size": world_size,
        "normalization": args.normalization, "dtype": str(dtype), "seed": args.seed,
        "warmup": args.warmup, "repeats": args.repeats,
        "expert_partition": "contiguous equal shards; non-expert parameters replicated",
        "ed_expansion": "original global top-k UNION experts owned by the token source rank",
        "capacity_scope": "floor(gamma*T_local*k/E) independently at each source before dispatch; no destination re-drop",
        "timing_scope": "gate+planning+dispatch+experts+combine" if args.scope == "layer" else "full decoder prefill + final-token lm_head; includes all EP communication",
        "timing_reduction": "max across ranks for each synchronized repetition, then median",
        "output_comparison": "first-layer MoE branch" if args.scope == "layer" else "final-position full-model logits",
        "environments": environments, "source_per_rank": sources,
        "limitations": ["Correctness-oriented Python expert loop; not a fused production MoE engine.",
                        "No NLL/PPL or task accuracy is computed.",
                        "ED adds only local routes; original top-k can cross GPUs.",
                        "Capacity is per source; destination load can reach the sum of source capacities.",
                        "First-layer timing excludes attention/embedding preparation; full scope includes them.",
                        "Fixed policy order and one process launch; repeat independent jobs to assess stability.",
                        "Bundled short text is repeated for functionality; it is not a standard quality dataset."]}, "results": []}
    for count in dict.fromkeys(args.tokens_per_rank):
        inputs = local_input(args, config, rank, count, token_ids, device)
        if args.scope == "layer":
            hidden = model.prepare(inputs)
            fn = lambda: model(hidden)
        else:
            fn = lambda: model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
        set_policy(model, "baseline", 1, "qwen")
        native_output = fn().detach().clone()
        set_policy(model, "baseline", 1, args.normalization)
        mode_output = native_output if args.normalization == "qwen" else fn().detach().clone()
        policies = [("baseline", None, args.normalization)]
        if args.normalization == "paper":
            policies.append(("native_weights_baseline", None, "qwen"))
        policies.extend((method, gamma, args.normalization)
                        for method in dict.fromkeys(args.methods) for gamma in dict.fromkeys(args.gammas))
        rows = []
        for method, gamma, normalization in policies:
            actual_method = "baseline" if gamma is None else method
            factor = 1.0 if gamma is None else gamma
            set_policy(model, actual_method, factor, normalization)
            timing = measure(fn, device, args.warmup, args.repeats)
            set_policy(model, actual_method, factor, normalization, capture=True)
            value = fn()
            error_mode = global_relative_l2(value, mode_output)
            error_native = global_relative_l2(value, native_output)
            routing = routing_summary(gather_objects(collect_records(model)))
            set_policy(model, actual_method, factor, normalization, capture=False)
            row = {"method": method, "gamma": gamma, "normalization": normalization, "timing": timing,
                   "relative_l2_vs_mode_baseline": error_mode, "relative_l2_vs_native_weights": error_native,
                   "routing": routing, "global_tokens_per_second": world_size * count / (timing["median_ms"] / 1000)}
            rows.append(row)
            if rank == 0:
                print(f"scope={args.scope} T/rank={count} {method} gamma={gamma}: "
                      f"critical-rank median={timing['median_ms']:.3f} ms L2={error_mode:.6f}", flush=True)
        ref_ms = rows[0]["timing"]["median_ms"]
        for row in rows:
            row["speedup_vs_ep_reference"] = ref_ms / row["timing"]["median_ms"]
        report["results"].append({"tokens_per_rank": count, "global_tokens": world_size * count, "rows": rows})
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        del inputs, native_output, mode_output, value
        if args.scope == "layer":
            del hidden
    if rank == 0:
        print(f"Saved: {args.output.resolve()}", flush=True)
    return report


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if min(args.tokens_per_rank) < 1 or args.warmup < 0 or args.repeats < 1:
        p.error("tokens/repeats must be positive; warmup must be nonnegative")
    if any(not math.isfinite(v) or v < 0 for v in args.gammas):
        p.error("gammas must be finite and nonnegative")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.expected_world_size:
        p.error(f"Expected {args.expected_world_size} ranks, got {world}; launch with torchrun")
    if args.device == "cuda":
        if not torch.cuda.is_available() or not dist.is_nccl_available():
            p.error("CUDA and NCCL are required for GPU EP; use a Linux CUDA PyTorch build")
        if local_rank >= torch.cuda.device_count():
            p.error("Not enough visible GPUs; torchrun parent must see all four GPUs")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo",
                            timeout=timedelta(minutes=20))
    try:
        run(args, rank, world, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
