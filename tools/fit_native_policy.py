"""Calibrate one native EP4 CWH policy per serving repeat."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from check_artifacts import check_capture
from cwh_v4.calibration import Batch, LAYERS, fit_layer, linear_owners
from cwh_v4.policy import hash24, read_policy, salt_for
from durable import atomic_json, sha
from runtime import ManagedServer, child, fresh_port

TOOLS = Path(__file__).resolve().parent


def native_replay(batch, rule):
    if rule is None:
        return batch.ids
    cold, warm, hot = (rule[name] for name in ("cold", "warm", "hot"))
    threshold = int(rule["replica_fraction"] * (1 << 24))
    salt = salt_for(rule["layer"], batch.call)
    moved = np.array([hash24(row, salt) < threshold for row in range(len(batch.ids))])
    ids = np.where(batch.ids == cold, warm, batch.ids)
    return np.where((batch.ids == hot) & moved[:, None], cold, ids)


def read_groups(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    groups = []
    for row in rows:
        ids = np.asarray(row["ids"], dtype=np.int64)
        weights = np.asarray(row["weights"], dtype=np.float32)
        if ids.shape != (row["actual_rows"], 8) or weights.shape != ids.shape:
            raise ValueError(f"Inconsistent EP4 Top-8 capture: {path}")
        groups.append([Batch(ids, weights, row["call"])])
    if len(groups) < 2:
        raise ValueError(f"Need at least two real capture batches: {path}")
    return groups


def fit_capture(trace):
    check_capture(trace)
    return dict(schema=2, target_ep_size=4, layers=[
        fit_layer(layer, read_groups(trace / f"train_layer{layer:02d}.jsonl"),
                  read_groups(trace / f"validation_layer{layer:02d}.jsonl"),
                  linear_owners(4), native_replay)
        for layer in range(LAYERS)
    ])


def calibrated_policy(args, folder, repeat, study_digest):
    root = args.run / "calibration" / f"rep_{repeat}"
    receipt = root / "COMPLETE.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        policy = root / previous["attempt"] / "policy.json"
        if previous["study_sha"] != study_digest or sha(policy) != previous["policy_sha256"]:
            raise RuntimeError("Stored CWH calibration differs from this study")
        return policy

    attempt = root / uuid4().hex[:12]
    attempt.mkdir(parents=True)
    start = time.monotonic()
    samples = (folder / "validation_mixed.jsonl").read_text().splitlines()
    samples = [line for line in samples if line.strip()]
    midpoint = len(samples) // 2
    for split, lines in (("train", samples[:midpoint]), ("validation", samples[midpoint:])):
        (attempt / f"{split}.jsonl").write_text("\n".join(lines) + "\n")
    trace = attempt / "capture"
    seed_policy = folder / "policy.json"
    params = SimpleNamespace(out=attempt, model=args.model, port=fresh_port(),
                             legacy_policy=seed_policy, concurrency=args.concurrency,
                             deadline=args.deadline)
    server = ManagedServer(params, "probe", "probe", "torch", None, capture=trace)
    server.env.update(CWH_CAPTURE_CAP="12", CWH_CAPTURE_STRIDE="4")
    with server:
        for split in ("train", "validation"):
            child([sys.executable, TOOLS / "benchmark_stream.py",
                   "--base-url", f"http://127.0.0.1:{params.port}",
                   "--workload", attempt / f"{split}.jsonl", "--mode", "policy_calibration",
                   "--concurrency", args.concurrency, "--output-tokens", 32, "--warmup-rounds", 1,
                   "--warmup", min(args.concurrency, 8), "--warmup-tokens", 16,
                   "--trace-marker", server.target / "marker", "--marker-value", split,
                   "--output-prefix", attempt / split],
                  args.deadline, attempt / f"{split}.log", monitor=server.p)
    policy = attempt / "policy.json"
    atomic_json(policy, fit_capture(trace))
    active = sum(cfg["enabled"] for cfg in read_policy(policy).values())
    print("CWH_CALIBRATED", repeat, "active_layers", active, policy, flush=True)
    atomic_json(receipt, dict(study_sha=study_digest, attempt=attempt.name,
                              policy_sha256=sha(policy), active_layers=active,
                              calibration_seconds=time.monotonic() - start))
    return policy
