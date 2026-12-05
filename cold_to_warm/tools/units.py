"""Shared unit definitions and result integrity checks."""
import hashlib
import json

from durable import sha


def spec_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_completion(path, identity):
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    if state["identity"] != identity:
        raise RuntimeError(f"Completion marker does not match this unit: {path}")
    expected = {f"result.{ext}" for ext in ("json", "csv")}
    if set(state["files"]) != expected:
        raise RuntimeError(f"Completion marker misses required files: {path}")
    for name, digest in state["files"].items():
        if sha(path.parent / name) != digest:
            raise RuntimeError(f"Completed output was modified: {path.parent / name}")
    return state


def configuration(test):
    if test == "quality":
        return 500, 1
    if test.endswith("_first"):
        return 128, 1
    if test.endswith("_stream"):
        return 128, 256
    return 800, 256


def unit_complete(prefix, arm, test, repeat, concurrency, requests, tokens):
    summary = json.loads(prefix.with_suffix(".json").read_text())
    if summary["mode"] != arm or summary["error_count"]:
        raise RuntimeError(f"Failed or mismatched result: {prefix}")
    if test == "quality":
        if summary["questions"] != requests:
            raise RuntimeError(f"Wrong question count: {prefix}")
    else:
        expected = {"success_count": requests, "request_count": requests, "total_output_tokens": requests * tokens,
                    "concurrency": concurrency, "repeat": repeat, "trace_enabled": False,
                    "workload": "test_" + test.split("_")[0]}
        if any(summary.get(k) != v for k, v in expected.items()) or not summary.get("warmup_ragged"):
            raise RuntimeError(f"Invalid timing conditions: {prefix}")
    if not prefix.with_suffix(".csv").is_file():
        raise RuntimeError(f"Missing request-level CSV: {prefix}")


