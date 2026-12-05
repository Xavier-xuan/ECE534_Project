"""EP OpenBookQA: zero-shot, closed-book, next-label accuracy.

Only the question and four choices enter Qwen's non-thinking chat prompt.
A/B/C/D logits after that prefix are compared in one full-model prefill. Gold
labels are used after inference for scoring, never as input. This is explicitly
NOT lm-eval's choice-text likelihood/acc_norm protocol or a free-text exam.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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

from . import MODEL_ID
from .ep_bench import sync
from .ep_chat import barrier, gather, validate_prompt_length
from .ep_loading import active_moe_tokens, load_model, packed_source_counts, set_policy
from .openbookqa_data import build_prompt, load_dataset
from .phase_profile import instrument_moe, summarize_profile

ROOT = Path(__file__).resolve().parent.parent
LABELS = ("A", "B", "C", "D")
PROTOCOL = "zero_shot_chat_label_logprob_v1"


def label_token_ids(tokenizer):
    """Fail rather than silently compare first tokens of multi-token labels."""
    ids = []
    for label in LABELS:
        encoded = tokenizer.encode(label, add_special_tokens=False)
        if len(encoded) != 1 or tokenizer.decode(encoded) != label:
            raise ValueError(f"Label {label!r} must be exactly one reversible tokenizer token")
        ids.append(encoded[0])
    if len(set(ids)) != 4:
        raise ValueError("Answer labels must map to four distinct token IDs")
    return ids


def tokenize_question(row, tokenizer, config, gammas, max_prompt_tokens, smoke=False, batch_capacity=False):
    prompt = build_prompt(row)
    if smoke:
        # Only a workflow check: random-model tokens do not represent English.
        ids = [b % config.vocab_size for b in hashlib.sha256(prompt.encode("utf-8")).digest()]
    else:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if batch_capacity:
        # Capacity is checked on the sum of real tokens in each source batch.
        # The per-question context limit still applies independently.
        if not 1 <= len(ids) <= max_prompt_tokens:
            raise ValueError(f"Prompt has {len(ids)} tokens; allowed range is 1..{max_prompt_tokens}. No silent truncation.")
        if len(ids) + 1 > config.max_position_embeddings:
            raise ValueError("Prompt exceeds the model context limit")
    else:
        for gamma in gammas:
            validate_prompt_length(len(ids), config, gamma, 1, max_prompt_tokens)
    return ids


def score_labels(logits, ids):
    """Classify the next token within A/B/C/D; never consumes a gold label."""
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] < 1:
        raise ValueError("Expected logits for one unpadded question")
    last = logits[0, -1, :].float()
    ids = torch.as_tensor(ids, dtype=torch.long, device=last.device)
    if ids.shape != (4,) or ids.unique().numel() != 4 or bool(((ids < 0) | (ids >= last.numel())).any()):
        raise ValueError("Expected four distinct in-vocabulary label token IDs")
    selected = last.index_select(0, ids)
    if not bool(torch.isfinite(last).all()):
        raise ValueError("Model produced nonfinite next-token logits")
    predicted = int(selected.argmax().item())
    unrestricted = int(last.argmax().item())
    return {"predicted_label": LABELS[predicted], "label_logits": selected.cpu().tolist(),
            "label_probs": selected.softmax(dim=-1).cpu().tolist(),
            "unrestricted_argmax_token_id": unrestricted,
            "unrestricted_is_label": unrestricted in ids.cpu().tolist()}


@torch.no_grad()
def score_one(model, input_ids, labels):
    output = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    return score_labels(output.logits, labels)


def assigned_indices(group, rank, world_size, count, batch_size_per_rank):
    """Fixed dataset-order partition, balanced even on the final partial batch."""
    start = group * world_size * batch_size_per_rank + rank
    return list(range(start, min(start + world_size * batch_size_per_rank, count), world_size))


def batch_workload(tokenized, indices, rank):
    lengths = [len(tokenized[index]) for index in indices]
    sequence_length = max(lengths, default=1)
    batch_rows = max(len(indices), 1)
    real_tokens = sum(lengths)
    return {"rank": rank, "indices": indices, "real_questions": len(indices),
            "real_tokens": real_tokens, "sequence_length": sequence_length,
            "batch_rows": batch_rows, "input_slots": batch_rows * sequence_length,
            "padded_tokens": batch_rows * sequence_length - real_tokens,
            "service_only": not indices}


def prepare_batch(tokenized, indices, pad_token_id, device):
    """Left-pad independent questions; precompute all masks outside timing.

    Empty source ranks have one attention-only placeholder and ZERO MoE tokens.
    They still enter every collective and execute experts for other sources.
    """
    stats = batch_workload(tokenized, indices, rank=0)
    shape = (stats["batch_rows"], stats["sequence_length"])
    inputs = torch.full(shape, pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros(shape, dtype=torch.long, device=device)
    for slot, index in enumerate(indices):
        ids = tokenized[index]
        inputs[slot, -len(ids):] = torch.tensor(ids, dtype=torch.long, device=device)
        mask[slot, -len(ids):] = 1
    positions = (mask.cumsum(-1) - 1).clamp_min_(0)
    # An unpadded batch takes the existing EP path without index/scatter overhead.
    active_indices = None if stats["padded_tokens"] == 0 else mask.reshape(-1).nonzero(as_tuple=True)[0]
    return {"input_ids": inputs, "attention_mask": mask, "position_ids": positions,
            "active_indices": active_indices, "real_questions": len(indices)}


@torch.no_grad()
def score_batch(model, batch, labels):
    """One full-model forward, with separate attention and shared source capacity."""
    with active_moe_tokens(model, batch["active_indices"]):
        return score_active_batch(model, batch, labels)


@torch.no_grad()
def score_active_batch(model, batch, labels):
    """The caller installs the MoE token indices outside the timed region."""
    output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   position_ids=batch["position_ids"], use_cache=False, logits_to_keep=1)
    count = batch["real_questions"]
    last = output.logits[:count, -1, :].float()
    if not bool(torch.isfinite(last).all()):
        raise ValueError("Model produced nonfinite next-token logits")
    label_ids = torch.as_tensor(labels, dtype=torch.long, device=last.device)
    if label_ids.shape != (4,) or label_ids.unique().numel() != 4 or bool(((label_ids < 0) | (label_ids >= last.shape[-1])).any()):
        raise ValueError("Expected four distinct in-vocabulary label token IDs")
    selected = last.index_select(-1, label_ids)
    # Batch device transfers, rather than synchronizing four logits per question.
    logits = selected.cpu().tolist()
    probs = selected.softmax(-1).cpu().tolist()
    predicted = selected.argmax(-1).cpu().tolist()
    unrestricted = last.argmax(-1).cpu().tolist()
    allowed = set(label_ids.cpu().tolist())
    return [{"predicted_label": LABELS[predicted[i]], "label_logits": logits[i],
             "label_probs": probs[i], "unrestricted_argmax_token_id": unrestricted[i],
             "unrestricted_is_label": unrestricted[i] in allowed} for i in range(count)]


def assigned_index(group, rank, world_size, count):
    """Return a real row index, or None for a last-batch service-only rank."""
    index = group * world_size + rank
    return index if index < count else None


def assemble_result(method, gamma, per_rank, num_questions, batch_size_per_rank=1, timing_repeats=1):
    """Exclude dummy predictions while retaining their synchronized latency."""
    predictions = sorted((row for rank in per_rank for row in rank["predictions"]), key=lambda row: row["index"])
    if [p["index"] for p in predictions] != list(range(num_questions)):
        raise ValueError("Each selected question must be evaluated exactly once")
    if len({p["id"] for p in predictions}) != num_questions:
        raise ValueError("Duplicate question IDs in predictions")
    samples = [rank["batch_ms"] for rank in per_rank]
    expected_groups = math.ceil(num_questions / (len(per_rank) * batch_size_per_rank))
    if any(len(values) != expected_groups for values in samples):
        raise ValueError("Ranks must execute all synchronized question batches")
    if any(not math.isfinite(value) or value <= 0 for values in samples for value in values):
        raise ValueError("Batch timings must be finite and positive")
    repetitions = [rank.get("batch_repeat_ms") for rank in per_rank]
    repeated = any(value is not None for value in repetitions)
    timing = {"per_rank_batch_ms": samples, "num_questions": num_questions}
    if repeated:
        if any(value is None or len(value) != expected_groups or
               any(len(group) != timing_repeats for group in value) for value in repetitions):
            raise ValueError("Ranks must record every timing repetition for every batch")
        if any(not math.isfinite(value) or value <= 0 for rank in repetitions for group in rank for value in group):
            raise ValueError("Repeat timings must be finite and positive")
        for rank, groups in enumerate(repetitions):
            if any(not math.isclose(samples[rank][g], statistics.median(values), rel_tol=1e-9)
                   for g, values in enumerate(groups)):
                raise ValueError("Per-rank batch timings must be medians of their repeats")
        critical_repeats = [[max(rank[group][repeat] for rank in repetitions)
                             for repeat in range(timing_repeats)] for group in range(expected_groups)]
        critical = [statistics.median(group) for group in critical_repeats]
        timing.update(per_rank_repeat_ms=repetitions, critical_repeat_ms=critical_repeats,
                      aggregation="sum_of_per_batch_median_of_rank_max")
    else:
        if timing_repeats != 1:
            raise ValueError("Missing repeated timing samples")
        critical = [max(values[group] for values in samples) for group in range(expected_groups)]
    timing["critical_batch_ms"] = critical
    return {"method": method, "gamma": gamma, "predictions": predictions,
            "timing": timing,
            "repeat_prediction_disagreements": sum(rank.get("repeat_prediction_disagreements", 0) for rank in per_rank),
            "peak_memory_allocated_gib": max(rank["peak_memory_allocated_gib"] for rank in per_rank)}


def save_report(report, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)


@contextmanager
def prepared_routes(model, inputs, workload, method):
    """Install real-token masks and ragged peer split sizes before starting the timer."""
    with active_moe_tokens(model, inputs["active_indices"]):
        if method == "ed_global_packed":
            counts = tuple(r["real_tokens"] for r in workload["ranks"])
            with packed_source_counts(model, counts):
                yield
        else:
            yield


@torch.no_grad()
def profile_policy(model, method, gamma, workloads, local_inputs, labels, device, repeats):
    set_policy(model, method, 1.0 if gamma is None else gamma, "qwen", capture=False)
    with prepared_routes(model, local_inputs[0][1], workloads[0], method):
        barrier()
        score_active_batch(model, local_inputs[0][1], labels)
    sync(device)
    samples = []
    with instrument_moe(model, device) as timer:
        for group, (_, inputs) in enumerate(local_inputs):
            group_samples = []
            with prepared_routes(model, inputs, workloads[group], method):
                for _ in range(repeats):
                    timer.reset()
                    sync(device)
                    barrier()
                    start = time.perf_counter()
                    score_active_batch(model, inputs, labels)
                    sync(device)
                    wall_ms = (time.perf_counter() - start) * 1000
                    group_samples.append({"wall_ms": wall_ms, "stage_ms": timer.totals()})
            samples.append(group_samples)
    return summarize_profile(gather(samples), device.type)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data" / "openbookqa")
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--limit", type=int, help="First N examples for preflight; omitted means the full split")
    p.add_argument("--gammas", type=float, nargs="+", default=[.5, 1.0, 1.5, 2.0])
    p.add_argument("--methods", nargs="+", choices=("td", "ed", "ed_global", "ed_global_packed", "ed_budget"),
                   default=["ed"])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--batch-size-per-rank", type=int, default=1,
                   help="Independent questions per GPU per forward; only real tokens consume MoE capacity")
    p.add_argument("--timing-repeats", type=int, default=1,
                   help="Time each batch this many times; score each question once, using the first repetition")
    p.add_argument("--profile-phases", action="store_true",
                   help="Run separate instrumented passes after every policy has finished normal timing")
    p.add_argument("--phase-repeats", type=int, default=3,
                   help="Instrumented repetitions per batch, only with --profile-phases (default: 3)")
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--expected-world-size", type=int, default=4)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke", action="store_true", help="Random tiny model / synthetic tokens; no quality result")
    p.add_argument("--output", type=Path, default=ROOT / "results" / "ep4_openbookqa.json")
    return p


@torch.no_grad()
def run(args, rank, world_size, device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    error = None
    model = source = config = tokenizer = rows = tokenized = dataset = labels = None
    workloads = local_inputs = None
    gammas = list(dict.fromkeys(args.gammas))
    batch_size = args.batch_size_per_rank
    try:
        rows, dataset = load_dataset(args.dataset_dir, args.split)
        full_size = len(rows)
        if args.limit is not None:
            if args.limit > full_size:
                raise ValueError(f"--limit exceeds split size {full_size}")
            rows = rows[:args.limit]
        dataset = {**dataset, "name": "OpenBookQA", "split": args.split, "full_split_size": full_size,
                   "num_examples": len(rows), "subset": len(rows) != full_size,
                   "selected_ids_sha256": hashlib.sha256(json.dumps([row["id"] for row in rows]).encode()).hexdigest()}
        model, config, source = load_model("full", args.snapshot, rank, world_size, device, dtype,
                                          smoke=args.smoke, seed=args.seed)
        if not args.smoke:
            tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
        labels = [ord(label) for label in LABELS] if args.smoke else label_token_ids(tokenizer)
        if max(labels) >= config.vocab_size:
            raise ValueError("Label IDs exceed the model vocabulary")
        tokenized = [tokenize_question(row, tokenizer, config, gammas, args.max_prompt_tokens, args.smoke,
                                      batch_capacity=True) for row in rows]
        num_groups = math.ceil(len(rows) / (world_size * batch_size))
        workloads = [{"group": group,
                      "ranks": [batch_workload(tokenized, assigned_indices(group, r, world_size, len(rows), batch_size), r)
                                for r in range(world_size)]} for group in range(num_groups)]
        for group in workloads:
            for workload in group["ranks"]:
                if not workload["real_tokens"]:
                    continue
                for gamma in gammas:
                    capacity = math.floor(gamma * workload["real_tokens"] * config.num_experts_per_tok / config.num_experts)
                    if capacity < 1:
                        raise ValueError(f"Zero expert capacity in group {group['group']}, rank {workload['rank']}, gamma={gamma}; increase batch size or gamma")
        pad_id = 0 if args.smoke else tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        if pad_id is None or not 0 <= pad_id < config.vocab_size:
            raise ValueError("Tokenizer needs a valid padding or EOS token")
        local_inputs = [(group["ranks"][rank]["indices"],
                         prepare_batch(tokenized, group["ranks"][rank]["indices"], pad_id, device))
                        for group in workloads]
        source.update(dataset_sha256=dataset["sha256"], selected_ids_sha256=dataset["selected_ids_sha256"],
                      tokenized_inputs_sha256=hashlib.sha256(json.dumps(tokenized).encode()).hexdigest(), label_token_ids=labels)
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = gather(error)
    if any(errors):
        raise RuntimeError("Preparation failed: " + "; ".join(e for e in errors if e))
    sources = gather(source)
    for key in ("dataset_sha256", "selected_ids_sha256", "tokenized_inputs_sha256", "revision", "config_sha256", "checkpoint_index_sha256", "label_token_ids"):
        if any(s.get(key) != sources[0].get(key) for s in sources):
            raise ValueError(f"Ranks disagree about {key}")
    environments = gather({"rank": rank, "hostname": platform.node(), "device": str(device),
                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                           "torch": torch.__version__, "cuda": torch.version.cuda})
    report = {"schema_version": 1, "metadata": {
        "experiment": "expert_parallel_openbookqa", "completed": False, "protocol": PROTOCOL,
        "pretrained": not args.smoke, "world_size": world_size,
        "model": "local_qwen3_moe_checkpoint" if not args.smoke else "tiny_random_qwen3_moe", "intended_model": MODEL_ID,
        "dataset": dataset, "normalization": "qwen", "dtype": str(dtype), "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "gammas": gammas, "methods": args.methods,
        "warmup": args.warmup, "label_token_ids": dict(zip(LABELS, labels)), "enable_thinking": False,
        "batch_size_per_rank": batch_size, "timing_repeats": args.timing_repeats,
        "moe_padding_excluded": True, "batch_workloads": workloads,
        "padding": "independent left-padded attention sequences with reset position IDs; padding excluded before all MoE gates and routing",
        "source_per_rank": sources, "environments": environments,
        "scoring": "argmax of next-token logits restricted to A/B/C/D after zero-shot non-thinking chat prompt; label_probs conditional on these four labels",
        "prompt_template": build_prompt({"question": "{question}", "choices": [{"label": label, "text": "{choice_" + label + "}"} for label in LABELS]}),
        "knowledge": "Data/Main questions and choices only; no facts, retrieval, exemplars or gold answer in model inputs",
        "baseline": "same EP backend; Qwen normalized original global top-k; no capacity, expansion or drop",
        "capacity": "floor(gamma*T_source*k/E) over all REAL prompt tokens in each source batch, excluding padding; ed expands on the source GPU, ed_global and ed_global_packed open all expert columns with the same source top-C. Packed dispatch uses per-batch real-token counts and expert-ordered payloads; ed_budget preserves admitted originals then proposes up to 4 global alternatives per deficient token in one round, at most k final experts; no destination re-drop",
        "assignment": "index=group*world_size*batch_size_per_rank+batch_slot*world_size+rank; every selected question scored once; empty source ranks serve collectives with zero source MoE tokens",
        "timing_note": "Each repetition measures synchronized full-model forward+label scoring. Take max rank per repetition, then median across repetitions for each batch, then sum across batches. This estimates one dataset sweep, not all repetitions combined. Includes padded attention work, MoE compaction/communication, service-only dense work and GPU sync; excludes loading/tokenization/input construction/mask installation/warmup/barriers/statistics gathering. Accuracy uses each question's first repetition only; accuracy CIs are not timing CIs.",
        "warmup_scope": "first batch of each policy, outside measured repetitions",
        "packed_layout_scope": "Host split sizes for packed dispatch are derived from the shared batch_workloads "
                               "and installed before timing. CUDA packing, dispatch, expert execution, reverse "
                               "dispatch and combination are inside the timed forward.",
        "phase_profile_repeats": args.phase_repeats if args.profile_phases else 0,
        "phase_profile_scope": "If requested, separate diagnostic forwards begin after all throughput sweeps. "
                               "One uninstrumented first-batch warmup per policy precedes its diagnostic forwards. "
                               "Rank and phase samples are in results[*].phase_profile.",
        "policy_order": "baseline, then requested methods and gamma order; fixed order can affect performance measurements",
        "limitations": ["Label accuracy is not lm-eval acc/acc_norm, free generation accuracy or a claim of matching the paper protocol.",
                        "The model is forced to choose among labels even if its unrestricted top token differs.",
                        "No teacher-forced candidate/answer tokens enter capacity competition; this is a prefill classification test.",
                        "Select gamma on validation before confirming on test; test sweeps are descriptive, not unbiased tuning.",
                        "Confidence intervals summarize question sampling uncertainty; no training-run or timing uncertainty is implied.",
                        "ED/TD capacity competition spans real tokens in the source batch; changing batch size or question grouping can change accuracy.",
                        "Timing repeats reuse identical batches and do not increase instantaneous token load or the number of independently scored questions.",
                        "Finite 500-question splits limit useful tokens per rank; padding is not high-load MoE work.",
                        "Random smoke results only verify the workflow."]}, "results": []}
    num_groups = len(workloads)
    if rank == 0:
        real_loads = [r["real_tokens"] for group in workloads for r in group["ranks"]]
        padded = sum(r["padded_tokens"] for group in workloads for r in group["ranks"])
        print(f"Full-model OpenBookQA: {len(rows)} unique questions, {num_groups} batches, "
              f"up to {batch_size} questions/rank; real tokens/rank/batch min/mean/max="
              f"{min(real_loads)}/{statistics.mean(real_loads):.1f}/{max(real_loads)}; "
              f"{padded} padding slots excluded from MoE; {args.timing_repeats} timing repeats", flush=True)
    label_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    policies = [("baseline", None)] + [(method, gamma) for method in dict.fromkeys(args.methods) for gamma in gammas]
    for method, gamma in policies:
        set_policy(model, method, 1.0 if gamma is None else gamma, "qwen", capture=False)
        with prepared_routes(model, local_inputs[0][1], workloads[0], method):
            for _ in range(args.warmup):
                barrier()
                score_active_batch(model, local_inputs[0][1], label_tensor)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        predictions, samples, all_repeats = [], [], []
        disagreements = 0
        for group, (indices, inputs) in enumerate(local_inputs):
            repetitions, first_scores = [], None
            with prepared_routes(model, inputs, workloads[group], method):
                for repeat in range(args.timing_repeats):
                    sync(device)
                    barrier()
                    start = time.perf_counter()
                    scores = score_active_batch(model, inputs, label_tensor)
                    sync(device)
                    repetitions.append((time.perf_counter() - start) * 1000)
                    if first_scores is None:
                        first_scores = scores
                    else:
                        disagreements += sum(a["predicted_label"] != b["predicted_label"]
                                             for a, b in zip(first_scores, scores, strict=True))
            all_repeats.append(repetitions)
            samples.append(statistics.median(repetitions))
            for slot, (index, scores) in enumerate(zip(indices, first_scores, strict=True)):
                row = rows[index]
                predictions.append({"id": row["id"], "index": index, "rank": rank, "group": group,
                                    "batch_slot": slot,
                                    "question": row["question"], "choices": row["choices"],
                                    "answer_key": row["answer_key"], "correct": scores["predicted_label"] == row["answer_key"],
                                    "prompt_tokens": len(tokenized[index]),
                                    "prompt_token_sha256": hashlib.sha256(json.dumps(tokenized[index]).encode()).hexdigest(),
                                    **scores})
            if rank == 0 and ((group + 1) % 10 == 0 or group + 1 == num_groups):
                print(f"{method} gamma={gamma}: batch {group + 1}/{num_groups}", flush=True)
        memory = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        per_rank = gather({"predictions": predictions, "batch_ms": samples, "batch_repeat_ms": all_repeats,
                           "repeat_prediction_disagreements": disagreements, "peak_memory_allocated_gib": memory})
        result = assemble_result(method, gamma, per_rank, len(rows), batch_size, args.timing_repeats)
        report["results"].append(result)
        if rank == 0:
            correct = sum(row["correct"] for row in result["predictions"])
            print(f"{method} gamma={gamma}: {correct}/{len(rows)} label accuracy={correct/len(rows):.4f}", flush=True)
            save_report(report, args.output)
    if args.profile_phases:
        for result in report["results"]:
            profile = profile_policy(model, result["method"], result["gamma"], workloads, local_inputs,
                                     label_tensor, device, args.phase_repeats)
            result["phase_profile"] = profile
            if rank == 0:
                print(f"Diagnostic {result['method']} gamma={result['gamma']}: "
                      f"instrumented sweep wall {profile['sweep_wall_ms']:.1f} ms; "
                      f"phases {profile['sweep_stage_ms']}", flush=True)
                save_report(report, args.output)
    report["metadata"]["completed"] = True
    if rank == 0:
        save_report(report, args.output)
        print(f"Saved: {args.output.resolve()}", flush=True)
    return report


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if any(not math.isfinite(g) or g <= 0 for g in args.gammas):
        p.error("gammas must be finite and positive")
    if args.warmup < 0 or args.max_prompt_tokens < 1 or args.expected_world_size < 1 or args.batch_size_per_rank < 1 or args.timing_repeats < 1 or args.phase_repeats < 1 or (args.limit is not None and args.limit < 1):
        p.error("limits/world size must be positive; warmup nonnegative")
    world, rank, local_rank = (int(os.environ.get(name, default)) for name, default in
                               (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")))
    if world != args.expected_world_size:
        p.error(f"Expected {args.expected_world_size} ranks, got {world}; launch with torchrun")
    if args.device == "cuda":
        if not torch.cuda.is_available() or (world > 1 and not dist.is_nccl_available()):
            p.error("CUDA and multi-rank NCCL are required")
        if local_rank >= torch.cuda.device_count():
            p.error("torchrun parent must see all requested GPUs")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if world > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=20))
    try:
        run(args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
