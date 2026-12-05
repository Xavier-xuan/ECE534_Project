"""Offline engine API baseline for the 4-GPU OpenBookQA prefill experiment."""
import argparse
import faulthandler
import hashlib
import json
import math
import os
import socket
import statistics
import time
from importlib.metadata import version
from pathlib import Path


def progress(message):
    print(f"{time.strftime('%H:%M:%S')} [native obqa {os.getpid()}] {message}", flush=True)


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def manifest(args):
    from transformers import AutoConfig, AutoTokenizer
    from .ep_openbookqa import label_token_ids, tokenize_question
    from .openbookqa_data import load_dataset
    rows, ds = load_dataset(args.dataset_dir, args.split)
    tok = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    cfg = AutoConfig.from_pretrained(args.snapshot, local_files_only=True)
    inputs = [tokenize_question(r, tok, cfg, [], 2048, batch_capacity=True) for r in rows]
    if len(rows) != 500 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected the entire 500-question split")
    return dict(split=args.split, revision=args.snapshot.resolve().name, dataset_sha256=ds["sha256"],
                checkpoint_index_sha256=hashlib.sha256((args.snapshot / "model.safetensors.index.json").read_bytes()).hexdigest(),
                config_sha256=hashlib.sha256((args.snapshot / "config.json").read_bytes()).hexdigest(),
                tokenized_inputs_sha256=digest(inputs), label_ids=label_token_ids(tok),
                rows=[dict(id=r["id"], answer=r["answer_key"], input_ids=i) for r, i in zip(rows, inputs, strict=True)])


def parse_sgl(outputs, inputs, labels):
    predictions = []
    for out, prompt in zip(outputs, inputs, strict=True):
        meta = out["meta_info"]
        if meta["prompt_tokens"] != len(prompt) or meta["completion_tokens"] != 1:
            raise ValueError("Unexpected prompt/completion length")
        (position,) = meta["output_token_ids_logprobs"]
        scores = {int(item[1]): float(item[0]) for item in position}
        if set(scores) != set(labels) or not all(map(math.isfinite, scores.values())):
            raise ValueError("Expected finite first-position scores for all four label IDs")
        predictions.append("ABCD"[max(range(4), key=lambda i: scores[labels[i]])])
    return predictions


def parse_vllm(outputs, inputs, labels):
    predictions = []
    for out, prompt in zip(outputs, inputs, strict=True):
        (result,) = out.outputs
        (token,) = result.token_ids
        if out.prompt_token_ids != prompt or token not in labels:
            raise ValueError("Unexpected prompt or non-label output")
        predictions.append("ABCD"[labels.index(token)])
    return predictions


def measure(rows, generate, parse, labels, warmup, repeats):
    timings, predictions, disagreements = [], [], 0
    for offset in range(0, len(rows), 256):
        batch = [r["input_ids"] for r in rows[offset:offset+256]]
        progress(f"batch {offset//256+1}: {len(batch)} prompts; "+
                 (f"{warmup} warmups then " if offset==0 else "")+f"{repeats} measured repeats")
        if offset == 0:
            for _ in range(warmup):
                parse(generate(batch), batch, labels)
        samples = []
        first = None
        for _ in range(repeats):
            start = time.perf_counter()
            outputs = generate(batch)  # synchronous engine API, through returned output
            samples.append((time.perf_counter() - start) * 1000)
            current = parse(outputs, batch, labels)
            if first is None:
                first = current
                predictions.extend(current)
            else:
                disagreements += sum(a != b for a, b in zip(first, current, strict=True))
        timings.append(samples)
    return timings, predictions, disagreements


def run_engine(args):
    progress("importing torch and checking visible GPUs")
    import torch
    if torch.cuda.device_count() != 4:
        raise RuntimeError("Launch one process with all four allocated GPUs visible")
    doc = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = doc["rows"]
    if len(rows) != 500 or digest([r["input_ids"] for r in rows]) != doc["tokenized_inputs_sha256"]:
        raise ValueError("Manifest is incomplete or token IDs differ")
    for key, filename in [("config_sha256", "config.json"), ("checkpoint_index_sha256", "model.safetensors.index.json")]:
        if hashlib.sha256((args.snapshot / filename).read_bytes()).hexdigest() != doc[key]:
            raise ValueError("Engine checkpoint differs from manifest")
    labels = doc["label_ids"]
    common = dict(model=str(args.snapshot), dtype="bfloat16")
    shutdown = None
    if args.engine == "vllm":
        from vllm import LLM, SamplingParams
        config = dict(**common, tensor_parallel_size=4, enable_expert_parallel=True, enable_prefix_caching=False,
                      max_model_len=2048, max_num_seqs=256, max_num_batched_tokens=32768, gpu_memory_utilization=.85)
        engine = LLM(**config)
        params = SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=labels, detokenize=False)
        def generate(batch):
            return engine.generate([{"prompt_token_ids": ids} for ids in batch], params, use_tqdm=False)
        parse = parse_vllm
    else:
        progress("importing sglang")
        import sglang
        config = dict(model_path=common["model"], dtype="bfloat16", tp_size=4, ep_size=4, context_length=2048,
                      max_running_requests=256, max_prefill_tokens=32768, chunked_prefill_size=32768,
                      disable_radix_cache=True, mem_fraction_static=.85, attention_backend="triton")
        progress("initializing sglang.Engine (includes worker startup and model loading)")
        engine = sglang.Engine(**config)
        shutdown = engine.shutdown
        def generate(batch):
            return engine.generate(input_ids=batch, sampling_params={"temperature": 0, "max_new_tokens": 1},
                                   return_logprob=True, logprob_start_len=-1, token_ids_logprob=labels)
        parse = parse_sgl
    try:
        progress(f"{args.engine} engine ready")
        timings, pred, disagreements = measure(rows, generate, parse, labels, args.warmup, args.repeats)
    finally:
        if shutdown:
            shutdown()
    elapsed = sum(map(statistics.median, timings))
    results = [dict(id=r["id"], answer=r["answer"], prediction=p) for r,p in zip(rows,pred,strict=True)]
    save(args.output, dict(schema="native_obqa_v1", completed=True, engine=args.engine, engine_version=version(args.engine),
         config=config, host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"), torch=str(torch.__version__),
         cuda=torch.version.cuda, gpus=[torch.cuda.get_device_name(i) for i in range(4)],
         provenance={k:v for k,v in doc.items() if k!="rows"}, warmup=args.warmup, repeats=args.repeats,
         timing_scope="synchronous offline engine.generate API wall time, excludes model loading, prompt encoding and result scoring",
         batch_repeat_ms=timings, total_ms=elapsed, questions_per_second=500000/elapsed,
         correct=sum(r["answer"]==r["prediction"] for r in results), repeat_prediction_disagreements=disagreements,
         predictions=results))
    print(f"{args.engine} saved {args.output}; {500000/elapsed:.1f} questions/s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["prepare", "sglang", "vllm"])
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, default=Path("data/openbookqa"))
    p.add_argument("--split", default="test", choices=["validation", "test"])
    p.add_argument("--manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1 or args.warmup < 0 or (args.engine!="prepare" and args.manifest is None):
        p.error("Engine runs require a manifest and positive repeats")
    if args.engine == "prepare":
        save(args.output, manifest(args))
    else:
        # Opt-in parent stack snapshots for a silent startup; never terminate the job.
        interval = int(os.environ.get("OBQA_TRACE_SECONDS", "0"))
        if interval > 0:
            faulthandler.dump_traceback_later(interval, repeat=True)
        try:
            run_engine(args)
        finally:
            if interval > 0:
                faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
