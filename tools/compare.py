#!/usr/bin/env python3
"""Run and resume a fixed-input serving comparison on one four-GPU node."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

from cwh_v4.policy import read_policy
from durable import atomic_copy, atomic_json, sha
from live_gate import verify_layout, verify_live
from report import write_report
from runtime import ManagedServer, Paused, child, enough, fresh_port, interrupted
from units import configuration, spec_hash, unit_complete, verify_completion

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
ARMS = {
    "native": (None, None, None, 128),
    "eplb0": ("eplb0", None, None, 128),
    "eplb4": ("eplb", None, None, 132),
    "v3_static": ("ratio", "triton", None, 128),
    "fusion_cw": ("fused_cw", "triton", 0.0, 128),
    "fusion_static": ("fused_ratio", "triton", None, 128),
}
SUITES = {
    "fusion": (("native", "v3_static", "fusion_cw", "fusion_static"), ("short", "long", "quality")),
    "full": (tuple(ARMS), ("short", "long", "quality")),
    "phase": (("native", "fusion_cw", "fusion_static"),
              ("short_first", "long_first", "short_stream", "long_stream")),
}
WORKLOAD_FILES = ("test_short.jsonl", "test_long.jsonl", "validation_mixed.jsonl")
REFERENCE = json.loads((ROOT / "results" / "v46_reference_inputs.json").read_text())


def schedule(suite, repeats):
    arms, tests = SUITES[suite]
    for repeat in range(repeats):
        shift = repeat % len(arms)
        order = arms[shift:] + arms[:shift]
        for test in tests:
            run_order = reversed(order) if test.startswith("long") else order
            for arm in run_order:
                yield repeat, test, arm


def staged_inputs(args):
    """Freeze the three workload files and the QA/policy inputs for resume."""
    folder = args.run / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    if args.workloads:
        workload_dir = args.workloads
    else:
        workload_dir = args.run / "prepared"
        source_digest = sha(args.sharegpt)
        prep_receipt = workload_dir / "source.json"
        current = {"source_sha256": source_digest,
                   "model_config_sha256": sha(args.model / "config.json"),
                   "splitter_sha256": sha(TOOLS / "prepare_splits.py"),
                   "prompt_extractor_sha256": sha(TOOLS / "prepare_workloads_v1.py")}
        if prep_receipt.exists():
            if json.loads(prep_receipt.read_text()) != current:
                raise RuntimeError("ShareGPT, the model config, or split code changed. Use a fresh --run.")
            manifest = json.loads((workload_dir / "manifest.json").read_text())
            for name in WORKLOAD_FILES:
                if sha(workload_dir / name) != manifest[name]["sha256"]:
                    raise RuntimeError(f"Prepared workload changed: {name}. Use a fresh --run.")
        else:
            child([sys.executable, TOOLS / "prepare_splits.py", "--source", args.sharegpt,
                   "--model", args.model, "--out", workload_dir],
                  args.deadline, args.session / "prepare.log")
            atomic_json(prep_receipt, current)

    origins = {name: workload_dir / name for name in WORKLOAD_FILES}
    qa_name = "questions" + args.qa.suffix
    origins.update({qa_name: args.qa, "policy.json": args.policy})
    hashes = {}
    for name, origin in origins.items():
        target = folder / name
        digest = sha(origin)
        if not target.exists():
            atomic_copy(origin, target)
        if sha(target) != digest:
            raise RuntimeError(f"Frozen input changed: {name}. Use a fresh --run.")
        hashes[name] = digest

    seen = set()
    for name in WORKLOAD_FILES:
        records = [json.loads(line) for line in (folder / name).read_text().splitlines() if line.strip()]
        ids = {r["request_id"] for r in records}
        prompts = {r["prompt"] for r in records}
        if (len(ids) != len(records) or len(prompts) != len(records) or seen.intersection(prompts)
                or len(records) < (32 if name.startswith("validation") else 800)):
            raise ValueError(f"Expected distinct, disjoint prompts and enough rows in {name}")
        if not name.startswith("validation") and len(records) != 800:
            raise ValueError(f"Expected 800 test prompts in {name}")
        seen.update(prompts)

    policy = folder / "policy.json"
    if sum(c["enabled"] for c in read_policy(policy).values()) != 19:
        raise ValueError("This comparison uses the V4.6 policy with 19 enabled layers.")
    return folder, qa_name, hashes


def run_unit(args, folder, qa_name, digest, repeat, test, arm, policy=None):
    out = args.run / "units" / f"rep_{repeat}" / arm / test
    complete = out / "COMPLETE.json"
    identity = spec_hash([digest, repeat, test, arm])
    if verify_completion(complete, identity):
        print("SKIP_COMPLETE", repeat, arm, test, flush=True)
        return
    requests, tokens = configuration(test)
    enough(args.deadline, 900 if requests == 800 else 420)
    attempt = out / "attempts" / uuid4().hex[:12]
    attempt.mkdir(parents=True)
    mode, backend, fraction, slots = ARMS[arm]
    policy = policy or folder / "policy.json"
    params = SimpleNamespace(out=attempt, model=args.model, port=fresh_port(), legacy_policy=policy,
                             concurrency=args.concurrency, deadline=args.deadline)
    server = ManagedServer(params, arm, mode, backend, fraction, policy=policy)
    monitor = server.target / "enable_cwh_monitor"
    monitor_requests = getattr(args, "monitor_requests", 0)
    monitor_during_time = getattr(args, "monitor_during_time", False)
    monitor_cwh = (monitor_requests or monitor_during_time) and test != "quality" \
        and mode in ("ratio", "fused_cw", "fused_ratio")
    if monitor_cwh:
        server.env.update(CWH_MONITOR_DIR=str(attempt / "monitor"),
                          CWH_MONITOR_MARKER=str(monitor))
    prefix = server.target / "result"
    allocation = {
        "job": os.getenv("SLURM_JOB_ID"),
        "node": os.getenv("SLURMD_NODENAME") or os.getenv("CWH_BENCH_NODE") or os.uname().nodename,
        "session": args.session.name,
    }
    state = {"identity": identity, "allocation": allocation, "started_epoch": time.time(),
             "policy_sha256": sha(policy) if mode in ("ratio", "fused_cw", "fused_ratio") else None}
    atomic_json(attempt / "state.json", {**state, "status": "RUNNING"})
    url = f"http://127.0.0.1:{params.port}"
    cmd = [sys.executable, TOOLS / ("evaluate_openbookqa.py" if test == "quality" else "benchmark_stream.py"),
           "--mode", arm, "--base-url", url, "--output-prefix", prefix]
    if test == "quality":
        cmd += ["--workers", "1", "--dataset", folder / qa_name]
    else:
        cmd += ["--workload", folder / ("test_" + test.split("_")[0] + ".jsonl"),
                "--repeat", repeat, "--concurrency", args.concurrency, "--output-tokens", tokens,
                "--warmup", max(32, args.concurrency * 2), "--warmup-rounds", 8,
                "--warmup-tokens", tokens, "--warmup-ragged", "--limit", requests]
        if arm in ("eplb0", "eplb4"):
            cmd += ["--eplb-server-log", server.target / "server.log"]
        if monitor_cwh and monitor_during_time:
            cmd += ["--trace-marker", monitor]
    try:
        with server:
            if arm in ("v3_static", "fusion_cw", "fusion_static"):
                verify_layout(server.target / "weight_audits", policy, arm)
            child(cmd, args.deadline, attempt / "client.log", monitor=server.p)
            unit_complete(prefix, arm, test, repeat, args.concurrency, requests, tokens)
            if monitor_cwh and monitor_requests:
                child([sys.executable, TOOLS / "benchmark_stream.py", "--mode", "cwh_monitor",
                       "--base-url", url, "--workload", folder / "validation_mixed.jsonl",
                       "--concurrency", args.concurrency, "--output-tokens", 64,
                       "--limit", monitor_requests, "--warmup-rounds", 0,
                       "--trace-marker", monitor, "--output-prefix", attempt / "monitor_requests"],
                      args.deadline, attempt / "monitor.log", monitor=server.p)
            files = {}
            for ext in ("json", "csv"):
                name = f"result.{ext}"
                atomic_copy(prefix.with_suffix("." + ext), out / name)
                files[name] = sha(out / name)
            receipt = {**state, "files": files, "expert_slots_per_layer": slots,
                       "completed_epoch": time.time()}
            atomic_json(complete, receipt)
            atomic_json(attempt / "state.json", {**receipt, "status": "COMPLETE"})
    except BaseException as err:
        atomic_json(attempt / "state.json", {**state, "status": "PAUSED" if isinstance(err, Paused)
                                           else "FAILED", "reason": str(err)})
        raise


def print_status(run):
    sessions = sorted((run / "sessions").glob("*/state.json"), key=lambda p: p.stat().st_mtime)
    if sessions:
        print(f"SESSION {sessions[-1].parent.name} {sessions[-1].read_text().strip()}")
    spec_file = run / "study.json"
    if not spec_file.exists():
        return
    spec = json.loads(spec_file.read_text())
    units = list(schedule(spec["suite"], spec["repeats"]))
    count = 0
    for repeat, test, arm in units:
        marker = run / "units" / f"rep_{repeat}" / arm / test / "COMPLETE.json"
        if verify_completion(marker, spec_hash([spec_hash(spec), repeat, test, arm])):
            count += 1
            print("COMPLETE", repeat, arm, test)
    print(f"{count}/{len(units)} complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "status", "report"))
    parser.add_argument("--suite", default="full", choices=SUITES)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--qa", type=Path)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--sharegpt", type=Path)
    data.add_argument("--workloads", type=Path)
    parser.add_argument("--policy", type=Path, default=ROOT / "policies" / "qwen3_v46.json")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--minutes", type=int, default=230)
    parser.add_argument("--reference-inputs", action="store_true", help="Require the archived input hashes")
    parser.add_argument("--static-policy", action="store_true", help="Use the frozen --policy as supplied")
    parser.add_argument("--monitor-requests", type=int, default=0,
                        help="Extra untimed requests per CWH server for expert-load sampling")
    parser.add_argument("--monitor-during-time", action="store_true",
                        help="Sample CWH layers during timed traffic for diagnostic runs")
    args = parser.parse_args()
    args.calibrate = not (args.static_policy or args.reference_inputs)
    if min(args.repeats, args.minutes) < 1 or not 1 <= args.concurrency <= 64:
        parser.error("Positive repeat and time counts, and concurrency in 1..64, are required.")
    if not 0 <= args.monitor_requests <= 32:
        parser.error("--monitor-requests must be in 0..32")
    if args.command == "plan":
        for repeat, test, arm in schedule(args.suite, args.repeats):
            print(repeat, test, arm, *configuration(test), sep="\t")
        return 0
    if args.run is None:
        parser.error("--run is required")
    args.run = args.run.resolve()
    if args.command == "status":
        print_status(args.run)
        return 0
    if args.command == "report":
        spec = json.loads((args.run / "study.json").read_text())
        write_report(args.run, spec, schedule(spec["suite"], spec["repeats"]), spec_hash(spec))
        return 0
    if not args.model or not args.qa or not (args.sharegpt or args.workloads):
        parser.error("run requires --model, --qa and either --sharegpt or --workloads.")
    if args.qa.suffix not in (".jsonl", ".json"):
        parser.error("--qa must use a .jsonl or .json file.")
    for name in ("model", "qa", "sharegpt", "workloads", "policy"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This run directory is already in use.")
        return run(args)


def run(args):
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    args.deadline = min(time.time() + args.minutes * 60, float(os.getenv("CWH_SAFE_DEADLINE", "inf")))
    args.session = args.run / "sessions" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    args.session.mkdir(parents=True)
    state_file = args.session / "state.json"
    state = {"stage": args.suite, "started_epoch": time.time(), "job": os.getenv("SLURM_JOB_ID")}
    atomic_json(state_file, {**state, "status": "STARTED"})
    try:
        env_path = args.session / "environment.json"
        cmd = [sys.executable, TOOLS / "preflight.py", "--gpu", "--model", args.model,
               "--qa", args.qa, "--out", env_path]
        if args.sharegpt:
            cmd += ["--source", args.sharegpt]
        child(cmd, args.deadline, args.session / "preflight.log")
        env = json.loads(env_path.read_text())
        folder, qa_name, hashes = staged_inputs(args)
        model = {name: sha(args.model / name) for name in ("config.json", "model.safetensors.index.json")}
        source = sha(args.sharegpt) if args.sharegpt else None
        reference_matches = (
            model == REFERENCE["model"] and hashes[qa_name] == REFERENCE["qa_sha256"]
            and all(hashes[name] == digest for name, digest in REFERENCE["files"].items())
            and hashes["policy.json"] in (REFERENCE["archived_policy_sha256"], REFERENCE["released_policy_sha256"])
            and (source is None or source == REFERENCE["sharegpt_sha256"])
        )
        if args.reference_inputs and not reference_matches:
            raise RuntimeError("Inputs differ from the archived V4.6 input hashes.")
        tokenizer = {
            name: sha(args.model / name) for name in
            ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt")
            if (args.model / name).is_file()
        }
        index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
        shard_bytes = {name: (args.model / name).stat().st_size for name in sorted(set(index.values()))}
        code_paths = sorted(TOOLS.glob("*.py")) + sorted((ROOT / "cwh_v4").glob("*.py"))
        spec = dict(suite=args.suite, repeats=args.repeats, concurrency=args.concurrency,
                    calibrate_policy=args.calibrate, monitor_requests=args.monitor_requests,
                    monitor_during_time=args.monitor_during_time,
                    inputs=hashes, model=model, tokenizer=tokenizer, shard_bytes=shard_bytes, source_sha256=source,
                    code={str(p.relative_to(ROOT)): sha(p) for p in code_paths},
                    versions={k: env[k] for k in ("python", "torch", "cuda", "vllm", "triton", "transformers")},
                    reference_inputs=reference_matches)
        spec_path = args.run / "study.json"
        if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
            raise RuntimeError("Run settings, inputs, code, or versions changed. Use a fresh --run.")
        atomic_json(spec_path, spec)
        digest = spec_hash(spec)
        child([sys.executable, TOOLS / "gpu_check_fusion.py", "--out", args.session / "fusion_cuda.json"],
              args.deadline, args.session / "fusion_cuda.log")
        verify_live(args.run, args.model, folder / "policy.json", folder / "validation_mixed.jsonl",
                    args.deadline, digest)
        units = list(schedule(args.suite, args.repeats))
        fitted = {}
        for repeat, test, arm in units:
            policy = None
            if args.calibrate and arm in ("v3_static", "fusion_cw", "fusion_static"):
                if repeat not in fitted:
                    from fit_native_policy import calibrated_policy
                    fitted[repeat] = calibrated_policy(args, folder, repeat, digest)
                policy = fitted[repeat]
            run_unit(args, folder, qa_name, digest, repeat, test, arm, policy)
        write_report(args.run, spec, units, digest)
        atomic_json(state_file, {**state, "status": "COMPLETE", "completed_epoch": time.time()})
        return 0
    except Paused as err:
        atomic_json(state_file, {**state, "status": "PAUSED", "reason": str(err)})
        print("PAUSED:", err, flush=True)
        return 75
    except BaseException as err:
        atomic_json(state_file, {**state, "status": "FAILED", "reason": str(err)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
