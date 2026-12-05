"""CPU tests for public runner identity, reporting and the one-token probe."""
import csv
from collections import Counter
import http.server
import importlib.metadata
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark_stream import one_request
from compare import ARMS, configuration, run_unit, schedule, staged_inputs
from cwh_v4.policy import read_policy, reference_ids, remap_weights, validate_audit
from durable import atomic_json, sha
from report import distribution, quality_pair, same_run, write_report
from units import spec_hash, verify_completion

ROOT = Path(__file__).resolve().parents[1]


class RunnerTests(unittest.TestCase):
    def test_plan_covers_all_arms_and_rotates(self):
        units = list(schedule("full", 3))
        self.assertEqual(len(units), 54)
        for repeat in range(3):
            short = [arm for i, test, arm in units if (i, test) == (repeat, "short")]
            long = [arm for i, test, arm in units if (i, test) == (repeat, "long")]
            self.assertEqual(set(short), set(ARMS))
            self.assertEqual(short[0], tuple(ARMS)[repeat])
            self.assertEqual(short, long[::-1])
        self.assertEqual(len(list(schedule("fusion", 1))), 12)
        self.assertEqual(len(list(schedule("phase", 1))), 12)
        self.assertEqual(configuration("long_first"), (128, 1))

    def test_inputs_can_be_staged_without_a_prior_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base / "data"
            data.mkdir()
            for stem, n in (("test_short", 800), ("test_long", 800), ("validation_mixed", 40)):
                (data / (stem + ".jsonl")).write_text("".join(
                    json.dumps({"request_id": i, "prompt": f"{stem} {i}"}) + "\n" for i in range(n)))
            qa = data / "qa.jsonl"
            qa.write_text("{}\n")
            args = SimpleNamespace(run=base / "run", workloads=data, qa=qa,
                                   policy=ROOT / "policies" / "qwen3_v46.json")
            frozen, _, hashes = staged_inputs(args)
            self.assertEqual(hashes["test_short.jsonl"], sha(frozen / "test_short.jsonl"))
            self.assertEqual(staged_inputs(args)[2], hashes)
            qa.write_text('{"changed": true}\n')
            with self.assertRaisesRegex(RuntimeError, "Frozen input changed"):
                staged_inputs(args)

    def test_completed_unit_cannot_be_reused_after_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "COMPLETE.json"
            self.assertIsNone(verify_completion(marker, "unit"))
            for name in ("result.json", "result.csv"):
                (root / name).write_text(name)
            files = {n: sha(root / n) for n in ("result.json", "result.csv")}
            atomic_json(marker, {"identity": "unit", "files": files})
            self.assertEqual(verify_completion(marker, "unit")["files"], files)
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                verify_completion(marker, "other")
            (root / "result.csv").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "modified"):
                verify_completion(marker, "unit")

    def test_completed_serving_unit_skips_server_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            args = SimpleNamespace(run=base, model=base / "model", concurrency=16,
                                   deadline=float("inf"), session=base / "session")

            class FakeServer:
                def __init__(self, params, arm, *_args, **_kwargs):
                    self.target = params.out / arm
                    self.target.mkdir()
                    self.p = object()

                def __enter__(self):
                    return self

                def __exit__(self, *unused):
                    return None

            def serve_test_process(command, *_args, **_kwargs):
                prefix = command[command.index("--output-prefix") + 1]
                atomic_json(prefix.with_suffix(".json"), dict(
                    mode="native", error_count=0, success_count=800, request_count=800,
                    total_output_tokens=800 * 256, concurrency=16, repeat=0, trace_enabled=False,
                    workload="test_short", warmup_ragged=True))
                prefix.with_suffix(".csv").write_text("request_id,error,output_tokens\n")

            with patch("compare.ManagedServer", FakeServer), patch("compare.child", side_effect=serve_test_process) as child:
                run_unit(args, base, "questions.jsonl", "spec", 0, "short", "native")
                run_unit(args, base, "questions.jsonl", "spec", 0, "short", "native")
                self.assertEqual(child.call_count, 1)
            self.assertTrue((base / "units/rep_0/native/short/COMPLETE.json").is_file())

    def test_fused_policy_reuses_cold_weight_slots(self):
        policy = read_policy(ROOT / "policies" / "qwen3_v46.json")
        self.assertEqual(sum(cfg["enabled"] for cfg in policy.values()), 19)
        active = next(cfg for cfg in policy.values() if cfg["enabled"])
        layer, hot, cold, warm = (active[k] for k in ("layer", "hot", "cold", "warm"))
        warm_slots = reference_ids([[cold, warm, hot]], active, fraction=0)
        self.assertEqual(warm_slots, [[warm, warm, hot]])
        self.assertEqual(reference_ids([[cold, warm, hot]], active, fraction=1), [[warm, warm, cold]])
        stream = []
        for l, cfg in policy.items():
            if not cfg["enabled"]:
                continue
            for kind in ("hot", "cold"):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    stream.append((f"model.layers.{l}.mlp.experts.{cfg[kind]}.{proj}.weight", (l, kind, proj)))
        counts = Counter()
        output = dict(remap_weights(stream, policy, counts))
        validate_audit(counts, policy)
        self.assertEqual(output[f"model.layers.{layer}.mlp.experts.{cold}.gate_proj.weight"], (layer, "hot", "gate_proj"))
        matches = [x for x in importlib.metadata.entry_points(group="vllm.general_plugins") if x.name == "cwh_v4"]
        self.assertEqual(len(matches), 1)

    def test_report_uses_same_allocation_and_omits_single_repeat_sd(self):
        spec = dict(suite="phase", repeats=1, concurrency=16, reference_inputs=False)
        digest = spec_hash(spec)
        units = [(0, "short_first", arm) for arm in ("native", "fusion_static")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for _, test, arm in units:
                path = root / "units" / "rep_0" / arm / test
                path.mkdir(parents=True)
                atomic_json(path / "result.json", dict(
                    mode=arm, error_count=0, success_count=128, request_count=128, total_output_tokens=128,
                    concurrency=16, repeat=0, trace_enabled=False, workload="test_short", warmup_ragged=True,
                    output_tokens_per_s=12.0 if arm == "native" else 13.2, wall_s=10.0,
                    p95_ttft_ms=2.0, p95_tpot_ms=None))
                with (path / "result.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["request_id", "error", "output_tokens"])
                    writer.writerows((i, "", 1) for i in range(128))
                atomic_json(path / "COMPLETE.json", dict(
                    identity=spec_hash([digest, 0, test, arm]),
                    files={name: sha(path / name) for name in ("result.json", "result.csv")},
                    expert_slots_per_layer=128, allocation=dict(job=arm, node="gpu", session="test")))
            data = write_report(root, spec, units, digest)
            self.assertAlmostEqual(data["contrasts"][0]["delta_all"]["mean"], 10)
            self.assertIsNone(data["contrasts"][0]["delta_all"]["sample_sd"])
            self.assertEqual(data["contrasts"][0]["delta_same_allocation"]["n"], 0)
            self.assertTrue((root / "summary" / "units.csv").is_file())
        self.assertAlmostEqual(distribution([10, 12])["sample_sd"], 2 ** .5)
        self.assertTrue(same_run({"allocation": {"job": None, "node": "a", "session": "b"}},
                                 {"allocation": {"job": None, "node": "a", "session": "b"}}))

    def test_paired_quality_tracks_changes_on_matched_questions(self):
        base = {"a": dict(gold="A", correct="1", prediction="A"),
                "b": dict(gold="A", correct="0", prediction="B")}
        candidate = {**base, "b": dict(gold="A", correct="1", prediction="A")}
        result = quality_pair(base, candidate)
        self.assertEqual(result["accuracy_delta_points"], 50)
        self.assertEqual(result["newly_correct"], 1)
        self.assertEqual(result["mcnemar_exact_p_two_sided"], 1)
        with self.assertRaisesRegex(ValueError, "identical question"):
            quality_pair(base, {"a": candidate["a"]})


class StreamTests(unittest.TestCase):
    def test_one_token_records_ttft_without_tpot(self):
        class Stream(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                tokens = request["max_tokens"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _ in range(tokens):
                    self.wfile.write(b'data: {"choices":[{"text":"A"}]}\n\n')
                finish = {"choices": [{"finish_reason": "length"}], "usage": {"completion_tokens": tokens}}
                self.wfile.write(("data: " + json.dumps(finish) + "\n\ndata: [DONE]\n\n").encode())

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stream) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                first = one_request(url, "model", {"prompt": "test"}, 1, 5)
                stream = one_request(url, "model", {"prompt": "test"}, 2, 5)
                self.assertEqual(first["output_tokens"], 1)
                self.assertEqual(first["error"], "")
                self.assertGreaterEqual(first["ttft_ms"], 0)
                self.assertEqual(first["tpot_ms"], "")
                self.assertGreaterEqual(stream["tpot_ms"], 0)
            finally:
                server.shutdown()
                thread.join()
