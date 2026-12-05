"""Synchronized EP chat: true greedy generation, baseline versus local-only ED.

Default ED modifies prompt prefill and then uses ordinary top-k cached decode.
The explicit recompute mode reruns the available prefix without a KV cache for
BOTH methods. It is a research comparison, not a cached-serving speed claim.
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
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from . import MODEL_ID
from .ep_bench import sync
from .ep_loading import load_model, set_policy

ROOT = Path(__file__).resolve().parent.parent


def gather(value):
    if not dist.is_initialized():
        return [value]
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def any_rank_active(active, device):
    if not dist.is_initialized():
        return active
    flag = torch.tensor(int(active), device=device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def barrier():
    if dist.is_initialized():
        dist.barrier()


def validate_prompt_length(length, config, gamma, max_new_tokens, max_prompt_tokens):
    if length < 1 or length > max_prompt_tokens:
        raise ValueError(f"Prompt has {length} tokens; allowed range is 1..{max_prompt_tokens}. No silent truncation.")
    if length + max_new_tokens > config.max_position_embeddings:
        raise ValueError("Prompt plus max_new_tokens exceeds the model context limit")
    capacity = math.floor(gamma * length * config.num_experts_per_tok / config.num_experts)
    if capacity < 1:
        raise ValueError(f"ED prompt capacity is zero for {length} tokens and gamma={gamma}; use a longer prompt or larger gamma")
    return capacity


def load_prompts(path=None, prompt=None):
    if prompt is not None:
        data = [{"id": "custom", "messages": [{"role": "user", "content": prompt}]}]
    else:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, list) or not data:
        raise ValueError("Prompts must be a nonempty JSON list")
    ids = set()
    for row in data:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Every prompt needs a nonempty string id")
        if row["id"] in ids:
            raise ValueError("Prompt ids must be unique")
        ids.add(row["id"])
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Each prompt requires a messages list")
        for message in messages:
            if (not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str) or not message["content"].strip()):
                raise ValueError("Messages need a supported role and nonempty text content")
        if messages[-1]["role"] != "user":
            raise ValueError("The last message must be a user turn to answer")
    return data


def eos_ids(config, tokenizer=None, snapshot=None):
    values = []
    candidates = [getattr(config, "eos_token_id", None), getattr(tokenizer, "eos_token_id", None)]
    generation_path = Path(snapshot) / "generation_config.json" if snapshot else None
    if generation_path and generation_path.is_file():
        candidates.append(json.loads(generation_path.read_text(encoding="utf-8" )).get("eos_token_id"))
    for candidate in candidates:
        if candidate is not None:
            values.extend(candidate if isinstance(candidate, list) else [candidate])
    if any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < config.vocab_size for v in values):
        raise ValueError("Invalid EOS token id in tokenizer/config")
    return sorted(set(values))


@torch.no_grad()
def generate_one(model, input_ids, *, method="baseline", gamma=1.0, ed_mode="prefill",
                 max_new_tokens=128, eos_token_ids=(), any_active=None):
    """One unpadded conversation per rank, with lockstep EOS handling.

    Every rank services remote experts until ALL requests finish. Inactive
    ranks perform dummy forwards whose tokens never enter the saved answer.
    e2e_ms includes this service; answer_completion_ms stops at local EOS/limit.
    The caller places a barrier before this function (outside its timer).
    """
    if method not in {"baseline", "ed"} or ed_mode not in {"prefill", "recompute"}:
        raise ValueError("Unsupported generation policy")
    if max_new_tokens < 1 or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError("Need one nonempty prompt and positive max_new_tokens")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and nonnegative")
    device = input_ids.device
    active_check = any_active or (lambda active: any_rank_active(active, device))
    use_cache = ed_mode == "prefill"
    set_policy(model, method, gamma, "qwen", capture=False)
    prefix = input_ids
    current = input_ids
    cache = None
    generated = []
    decode_times = []
    stop_ids = set(eos_token_ids)
    active = True
    global_active = True
    steps = dummy_steps = 0
    completion = prefill_ms = None
    finish_reason = "length"
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    while global_active:
        was_active = active
        step_start = time.perf_counter()
        output = model(input_ids=current, past_key_values=cache if use_cache else None,
                       use_cache=use_cache, logits_to_keep=1)
        token = int(output.logits[:, -1, :].argmax(dim=-1).item())
        cache = output.past_key_values if use_cache else None
        if use_cache and cache is None:
            raise RuntimeError("Model did not return the requested KV cache")
        del output
        sync(device)
        step_ms = (time.perf_counter() - step_start) * 1000
        if steps == 0:
            prefill_ms = step_ms
        elif was_active:
            decode_times.append(step_ms)
        if was_active:
            generated.append(token)
            if token in stop_ids:
                active, finish_reason = False, "eos"
            elif len(generated) >= max_new_tokens:
                active, finish_reason = False, "length"
            if not active:
                completion = (time.perf_counter() - start) * 1000
            if not use_cache:
                prefix = torch.cat((prefix, input_ids.new_tensor([[token]])), dim=1)
        else:
            dummy_steps += 1
        steps += 1
        # This collective prevents one rank leaving the expert all-to-alls
        # early. Stop decision overhead belongs to batch e2e, not forward ms.
        global_active = active_check(active)
        if global_active:
            if use_cache:
                current = input_ids.new_tensor([[generated[-1]]])
                if steps == 1:
                    set_policy(model, "baseline", 1.0, "qwen", capture=False)
            else:
                current = prefix
    sync(device)
    elapsed = (time.perf_counter() - start) * 1000
    return {"generated_token_ids": generated, "generated_tokens": len(generated),
            "finish_reason": finish_reason, "prefill_ms": prefill_ms,
            "decode_ms_samples": decode_times, "answer_completion_ms": completion,
            "e2e_ms": elapsed, "synchronized_steps": steps, "dummy_steps": dummy_steps,
            "peak_memory_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--smoke", action="store_true", help="Random tiny model, synthetic tokens: no real chat quality claim")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--expected-world-size", type=int, default=4)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--prompts", type=Path, default=ROOT / "data" / "chat_prompts.json")
    source.add_argument("--prompt", help="One user prompt, replicated to all ranks")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--ed-mode", choices=("prefill", "recompute"), default="prefill")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--enable-thinking", action="store_true", help="Experimental template check only: Qwen advises against greedy thinking; off by default")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, default=ROOT / "results" / "ep4_chat.json")
    return p


@torch.no_grad()
def run(args, rank, world_size, device):
    model = config = source = tokenizer = prompts = prepared = stops = None
    error = None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        prompts = load_prompts(args.prompts, args.prompt)
        if len(prompts) != 1 and len(prompts) % world_size:
            raise ValueError(f"Use one prompt (replicated), or a multiple of {world_size} prompts (one per rank per group)")
        model, config, source = load_model("full", args.snapshot, rank, world_size, device, dtype,
                                          smoke=args.smoke, seed=args.seed)
        if not args.smoke:
            tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
        stops = [] if args.smoke else eos_ids(config, tokenizer, args.snapshot)
        prepared = []
        rows = prompts if len(prompts) == 1 else prompts[rank::world_size]
        for row in rows:
            if args.smoke:
                raw = json.dumps(row["messages"], ensure_ascii=False).encode("utf-8")
                ids = [b % config.vocab_size for b in hashlib.sha256(raw).digest()]
            else:
                ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True,
                                                    enable_thinking=args.enable_thinking)
            capacity = validate_prompt_length(len(ids), config, args.gamma, args.max_new_tokens, args.max_prompt_tokens)
            prepared.append((row, torch.tensor([ids], dtype=torch.long, device=device), capacity))
        source.update(prompts_sha256=hashlib.sha256(json.dumps(prompts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
                      input_policy="replicated_prompt_one_request_per_rank" if len(prompts) == 1 else "one_independent_conversation_per_rank")
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = gather(error)
    if any(errors):
        raise RuntimeError("Model/input preparation failed: " + "; ".join(e for e in errors if e))
    sources = gather(source)
    for key in ("prompts_sha256", "revision", "config_sha256", "checkpoint_index_sha256"):
        if len({s.get(key) for s in sources}) != 1:
            raise ValueError(f"Ranks disagree about {key}")
    environments = gather({"rank": rank, "hostname": platform.node(), "device": str(device),
                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                           "torch": torch.__version__, "cuda": torch.version.cuda})
    report = {"schema_version": 1, "metadata": {
        "experiment": "expert_parallel_chat", "pretrained": not args.smoke, "world_size": world_size,
        "model": "local_qwen3_moe_checkpoint" if not args.smoke else "tiny_random_qwen3_moe",
        "intended_model": MODEL_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "dtype": str(dtype), "seed": args.seed,
        "ed_mode": args.ed_mode, "gamma": args.gamma, "normalization": "qwen", "decoding": "greedy",
        "enable_thinking": args.enable_thinking, "max_new_tokens": args.max_new_tokens,
        "repeats": args.repeats, "warmup": args.warmup, "eos_token_ids": stops,
        "source_per_rank": sources, "environments": environments,
        "policy_order": "baseline then ed for even repeats; ed then baseline for odd repeats",
        "timing_note": "Forward timers include model and greedy token selection, exclude tokenization/reporting. Batch e2e includes stop collectives and dummy service after local EOS. Answer completion stops at local EOS/limit. Load/warmup excluded.",
        "baseline": "same EP backend, unmodified Qwen normalized global top-k, no capacity/drop/expansion",
        "ed_policy": "ED prompt prefill followed by baseline cached decode" if args.ed_mode == "prefill" else "ED full available prefix on every step; both methods disable KV cache",
        "capacity": "floor(gamma*T_source*k/E); expansion only to source GPU experts",
        "limitations": ["Greedy decoding for a controlled comparison; not Qwen's recommended sampling quality benchmark.",
                        "Answer differences are not accuracy scores; manual/task-specific evaluation is needed.",
                        "Different answer lengths confound e2e ratios. Use fixed-workload ep_bench for speed conclusions.",
                        "Synchronous fixed batches with dummy service after EOS, not continuous batching or an online chat server.",
                        "Recompute changes earlier prefix states as capacity competition grows; it is distinct from cached generation."]}, "runs": []}
    for group, (row, inputs, capacity) in enumerate(prepared):
        for method in ("baseline", "ed"):
            for _ in range(args.warmup):
                barrier()
                generate_one(model, inputs, method=method, gamma=args.gamma, ed_mode=args.ed_mode,
                             max_new_tokens=min(2, args.max_new_tokens), eos_token_ids=stops)
        for repeat in range(args.repeats):
            methods = ("baseline", "ed") if repeat % 2 == 0 else ("ed", "baseline")
            for method in methods:
                sync(device)
                barrier()
                value = generate_one(model, inputs, method=method, gamma=args.gamma, ed_mode=args.ed_mode,
                                     max_new_tokens=args.max_new_tokens, eos_token_ids=stops)
                answer = tokenizer.decode(value["generated_token_ids"], skip_special_tokens=True) if tokenizer else "[SMOKE random token IDs] " + " ".join(map(str, value["generated_token_ids"]))
                local = {"id": row["id"], "rank": rank, "messages": row["messages"], "prompt_tokens": inputs.shape[1],
                         "prompt_token_sha256": hashlib.sha256(inputs.cpu().numpy().tobytes()).hexdigest(),
                         "ed_prefill_capacity": capacity, "answer": answer, **value}
                all_prompts = gather(local)
                e2e = max(p["e2e_ms"] for p in all_prompts)
                tokens = sum(p["generated_tokens"] for p in all_prompts)
                report["runs"].append({"method": method, "repeat": repeat, "group": group, "prompts": all_prompts,
                                       "critical_prefill_ms": max(p["prefill_ms"] for p in all_prompts),
                                       "critical_e2e_ms": e2e, "global_generated_tokens": tokens,
                                       "throughput_tokens_per_s": tokens / (e2e / 1000)})
                if rank == 0:
                    print(f"group={group} repeat={repeat} {method}: prefill={report['runs'][-1]['critical_prefill_ms']:.2f}ms batch={e2e:.2f}ms {tokens} tokens", flush=True)
                    for prompt in all_prompts:
                        print(f"  rank {prompt['rank']} {prompt['id']} [{prompt['finish_reason']}]: {prompt['answer']}", flush=True)
            if rank == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if rank == 0:
        print(f"Saved: {args.output.resolve()}", flush=True)
    return report


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not math.isfinite(args.gamma) or args.gamma <= 0:
        p.error("gamma must be finite and positive")
    if min(args.max_new_tokens, args.max_prompt_tokens, args.repeats, args.expected_world_size) < 1 or args.warmup < 0:
        p.error("token limits/repeats/world size must be positive; warmup nonnegative")
    world, rank, local_rank = (int(os.environ.get(name, default)) for name, default in
                               (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")))
    if world != args.expected_world_size:
        p.error(f"Expected {args.expected_world_size} ranks, got {world}; launch with torchrun")
    if args.enable_thinking and rank == 0:
        print("WARNING: this controlled comparison uses greedy decoding. Qwen advises sampling for thinking; this flag is only a template/mechanism check, not a recommended quality setting.", flush=True)
    if args.device == "cuda":
        if not torch.cuda.is_available() or (world > 1 and not dist.is_nccl_available()):
            p.error("GPU EP requires CUDA and, for multiple ranks, Linux NCCL")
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
