"""Measure one vLLM OpenBookQA policy, using the project's exact tokenized prompts and timer."""
import argparse
import hashlib
import json
import math
import os
import socket
from importlib.util import find_spec
from importlib.metadata import version
from pathlib import Path
from statistics import median


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_readouts(proof, num_questions):
    expected_layers = 48 * num_questions
    custom_per_rank = set()
    local_calls = 0
    for worker in proof:
        readout = worker["prompt_final"]
        if (readout["prompt_final_rows"] != num_questions or readout["scheduled_steps"] < 1
                or readout["custom_token_layers"] + readout["native_token_layers"] != expected_layers
                or readout["wrong_expert_counts"] or readout["wrong_weights"]):
            raise RuntimeError(f"Prompt-final top-8 replay failed on rank {worker['rank']}: {readout}")
        custom_per_rank.add(readout["custom_token_layers"])
        local_calls += readout["expected_local_calls"]
    if len(custom_per_rank) != 1 or local_calls != 8 * custom_per_rank.pop():
        raise RuntimeError("Inconsistent prompt-final calls across the four expert shards")


def measure_batches(rows, batch_size, measure, generate, parse, labels, warmup, repeats):
    timings, predictions, disagreements = [], [], 0
    repeat_correct = [0] * repeats
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        warmups = warmup if start == 0 else 0
        batch_correct = []

        def record(outputs, prompts, label_ids):
            prediction = parse(outputs, prompts, label_ids)
            batch_correct.append(sum(r["answer"] == pred for r,pred in zip(batch,prediction,strict=True)))
            return prediction

        samples, labels_out, changes = measure(batch, generate, record, labels, warmups, repeats)
        if len(batch_correct) not in {repeats, repeats+warmups}:
            raise RuntimeError("Unexpected evaluator timing or warmup protocol")
        for i,correct in enumerate(batch_correct[-repeats:]):
            repeat_correct[i] += correct
        timings.extend(samples)
        predictions.extend(labels_out)
        disagreements += changes
    return timings, predictions, disagreements, repeat_correct


def audit_rows(directory, policy, gamma, groups, min_weight):
    if policy in {"native", "native_k4", "native_k2"}:
        if min_weight != 0.:
            raise RuntimeError("Stock vLLM expects zero route weight cutoff")
        if list(directory.glob("rank-*.json")):
            raise RuntimeError("Unexpected plugin forward in native vLLM run")
        return []
    paths = sorted(directory.glob("rank-*.json"))
    if [p.name for p in paths] != [f"rank-{r}.json" for r in range(4)]:
        raise RuntimeError(f"Expected four vLLM worker forward records in {directory}")
    records = list(map(read_json, paths))
    for rank, record in enumerate(records):
        if (record["rank"], record["policy"], float(record["gamma"]), int(record["groups"]),
                float(record["min_weight"])) != (
            rank, policy, gamma, groups, min_weight
        ):
            raise RuntimeError(f"Incorrect worker configuration: {record}")
        backend = ("v2_fast_experts" if policy in {"final_ed","top4_ed","top4_final_ed","fast_local_ed","fast_ed","fast_exec_ed","tile_ed","tile_anchor_ed","rank_ed","rank_local_ed"}
                   else "vllm_batched_triton")
        if (record["first_expert"], record["local_experts"], record["total_layers"],
                record["backend"]) != (32*rank, 32, 48, backend):
            raise RuntimeError(f"Unexpected expert shard or backend: {record}")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, choices=[16, 500], default=500)
    p.add_argument("--batch-size", type=int, default=256, help="Questions per synchronous vLLM API call (16–256)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--v2-replay", action="store_true",
                   help="Measure real expert rows and GPU phases on a separate replay after API timing")
    args = p.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        p.error("At least one warmup and timed API call are required")
    if not 16 <= args.batch_size <= 256:
        p.error("--batch-size must be between 16 and 256")
    if args.output.exists():
        p.error("Result already exists")

    import torch
    from vllm import LLM, SamplingParams
    from capacity_qwen.native_obqa import digest, measure, parse_vllm, save

    if version("vllm").split("+", 1)[0] != "0.11.0" or version("transformers") != "4.56.2":
        raise RuntimeError("Expected existing vllm==0.11.0, transformers==4.56.2 evaluation environment")
    if torch.cuda.device_count() != 4:
        raise RuntimeError("Expected four GPUs visible to the parent process")
    manifest = read_json(args.manifest)
    rows = manifest["rows"]
    if len(rows) != 500 or len({r["id"] for r in rows}) != 500 or (
        digest([r["input_ids"] for r in rows]) != manifest["tokenized_inputs_sha256"]
    ):
        raise RuntimeError("Incomplete or modified manifest")
    for key, name in (("config_sha256", "config.json"), ("checkpoint_index_sha256", "model.safetensors.index.json")):
        if hashlib.sha256((args.snapshot / name).read_bytes()).hexdigest() != manifest[key]:
            raise RuntimeError(f"Manifest does not match {name}")
    rows = rows[:args.limit]
    policy = os.environ["QWEN_ED_POLICY"]
    gamma = float(os.environ["QWEN_ED_GAMMA"])
    groups = int(os.environ["QWEN_ED_GROUPS"])
    min_weight = float(os.environ["QWEN_ED_MIN_WEIGHT"])
    audit = Path(os.environ["QWEN_ED_AUDIT_DIR"])
    if not audit.is_dir() or any(audit.iterdir()):
        raise RuntimeError("Each engine process requires a fresh audit directory")
    plugin_spec = find_spec("vllm_global_drop")
    if plugin_spec is None or plugin_spec.origin is None:
        raise RuntimeError("Install vllm_global_drop in the vLLM worker environment")
    plugin_dir = Path(plugin_spec.origin).parent
    source_hash = hashlib.sha256()
    for source in sorted(plugin_dir.glob("*.py")):
        source_hash.update(source.name.encode() + b"\0" + source.read_bytes())
    config = dict(dtype="bfloat16", tensor_parallel_size=4, data_parallel_size=1,
                  enable_expert_parallel=True, enforce_eager=True, enable_prefix_caching=False,
                  distributed_executor_backend="mp", max_model_len=2048, max_num_seqs=args.batch_size,
                  max_num_batched_tokens=32768, gpu_memory_utilization=.85, seed=0)
    if args.v2_replay:
        config["worker_extension_cls"] = "vllm_global_drop.worker_probe.ReplayProbe"
    native_k = {"native_k4": 4, "native_k2": 2}.get(policy)
    hf_overrides = {"num_experts_per_tok": native_k} if native_k is not None else {}
    model = LLM(model=str(args.snapshot.resolve()), hf_overrides=hf_overrides, **config)
    effective_k = model.llm_engine.model_config.hf_text_config.num_experts_per_tok
    if effective_k != (native_k or 8):
        raise RuntimeError(f"Unexpected number of experts per token for {policy}: {effective_k}")
    labels = manifest["label_ids"]
    sampling = SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=labels, detokenize=False)

    def generate(prompts):
        return model.generate([{"prompt_token_ids": ids} for ids in prompts], sampling, use_tqdm=False)

    timings, predictions, disagreements, repeat_correct = measure_batches(
        rows, args.batch_size, measure, generate, parse_vllm, labels, args.warmup, args.repeats
    )
    proof = audit_rows(audit, policy, gamma, groups, min_weight)
    if any(not math.isfinite(t) or t <= 0 for batch in timings for t in batch):
        raise ValueError("Invalid generation timing")
    elapsed = sum(median(batch) for batch in timings)
    replay = None
    if args.v2_replay and policy not in {"native", "native_k4", "native_k2"}:
        if model.collective_rpc("qwen_ed_begin_replay") != [True]*4:
            raise RuntimeError("Incomplete worker replay setup")
        for offset in range(0, len(rows), args.batch_size):
            batch = [r["input_ids"] for r in rows[offset:offset+args.batch_size]]
            parse_vllm(generate(batch), batch, labels)
        proof_replay = sorted(model.collective_rpc("qwen_ed_end_replay"), key=lambda r: r["rank"])
        if [r["rank"] for r in proof_replay] != list(range(4)):
            raise RuntimeError("Incomplete worker replay")
        if policy in {"final_ed", "top4_final_ed"}:
            validate_readouts(proof_replay, len(rows))
        replicated = {r["token_layers"] for r in proof_replay}
        if len(replicated)!=1 or min(replicated)<=0:
            raise RuntimeError("Workers saw different logical token counts")
        for r in proof_replay:
            if not 0 <= r["remote_outside_top8"] <= r["outside_top8"] <= r["admitted"] <= r["slots"]:
                raise RuntimeError("Impossible expert counts in replay")
            if policy == "td" and r["outside_top8"]:
                raise RuntimeError("Token Drop admitted a pair outside the original top-8")
            if policy in {"local_ed", "fast_local_ed", "rank_local_ed", "td"} and r["remote_outside_top8"]:
                raise RuntimeError("Locally restricted routing admitted a new expert outside the token's logical source")
        token_layers = replicated.pop()
        expected = sum(len(r["input_ids"]) for r in rows) * 48
        replay = dict(per_rank=proof_replay, expected_token_layers=expected,
                      measured_token_layers=token_layers, coverage=token_layers/expected,
                      experts_per_observed_token=sum(r["admitted"] for r in proof_replay)/token_layers)
    save(args.output, dict(schema=1, config=config, hf_overrides=hf_overrides, effective_k=effective_k,
         policy=policy, gamma=gamma, groups=groups, min_weight=min_weight,
         vllm=version("vllm"), torch=str(torch.__version__), cuda=torch.version.cuda,
         gpus=[torch.cuda.get_device_name(i) for i in range(4)], host=socket.gethostname(),
         job=os.environ["SLURM_JOB_ID"], provenance={k:v for k,v in manifest.items() if k!="rows"},
         warmup=args.warmup, repeats=args.repeats, batch_size=args.batch_size, timings_ms=timings, total_ms=elapsed,
         qps=len(rows)*1000/elapsed, n=len(rows), repeat_prediction_disagreements=disagreements,
         repeat_correct=repeat_correct,
         plugin_sha256=source_hash.hexdigest(), correct=sum(r["answer"] == pred for r, pred in zip(rows, predictions, strict=True)),
         replay=replay, predictions=[dict(id=r["id"], prediction=pred, answer=r["answer"])
                      for r,pred in zip(rows,predictions,strict=True)], worker_audit=proof))
    print(f"{policy} gamma={gamma} groups={groups}: {len(rows)*1000/elapsed:.1f} questions/s", flush=True)


if __name__ == "__main__":
    main()
