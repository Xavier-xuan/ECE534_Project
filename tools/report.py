"""Summarize verified units with matched comparisons and repeat-level variability."""
import csv
import json
import math
import statistics

from durable import atomic_json
from units import configuration, spec_hash, unit_complete, verify_completion

PERF = ("output_tokens_per_s", "median_ttft_ms", "p95_ttft_ms", "median_tpot_ms", "p95_tpot_ms")
EPLB = ("eplb_updates_warmup", "eplb_updates_during_test")
CONTRASTS = (
    ("native", "eplb0"), ("native", "eplb4"), ("eplb0", "eplb4"),
    ("native", "v3_static"), ("native", "fusion_cw"), ("native", "fusion_static"),
    ("eplb0", "fusion_static"), ("eplb4", "fusion_static"),
    ("v3_static", "fusion_static"), ("fusion_cw", "fusion_static"),
)


def read_rows(path, id_field, count):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {r[id_field]: r for r in rows}
    if len(rows) != count or len(indexed) != count or any(r["error"] for r in rows):
        raise ValueError(f"Invalid request table: {path}")
    return indexed


def quality_pair(base, candidate):
    if base.keys() != candidate.keys() or any(base[k]["gold"] != candidate[k]["gold"] for k in base):
        raise ValueError("Paired quality must use identical question IDs and answers.")
    gained = sum(int(candidate[k]["correct"]) > int(base[k]["correct"]) for k in base)
    lost = sum(int(candidate[k]["correct"]) < int(base[k]["correct"]) for k in base)
    discordant = gained + lost
    tail = sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1))
    return {
        "newly_correct": gained, "newly_wrong": lost,
        "prediction_changes": sum(base[k]["prediction"] != candidate[k]["prediction"] for k in base),
        "accuracy_delta_points": 100 * (gained - lost) / len(base),
        "mcnemar_exact_p_two_sided": min(1.0, 2 * tail / (1 << discordant)),
    }


def distribution(values):
    numeric = [x for x in values if x is not None]
    if not numeric:
        return {"n": 0, "mean": None, "sample_sd": None}
    return {"n": len(numeric), "mean": statistics.mean(numeric),
            "sample_sd": statistics.stdev(numeric) if len(numeric) > 1 else None}


def same_run(a, b):
    x, y = a["allocation"], b["allocation"]
    return bool(x["node"] and x["node"] == y["node"] and
                (x["job"] == y["job"] if x["job"] and y["job"] else x["session"] == y["session"]))


def write_report(run, spec, schedule, digest):
    rows, answers, matched_ids, groups = {}, {}, {}, {}
    for repeat, test, arm in schedule:
        path = run / "units" / f"rep_{repeat}" / arm / test
        marker = verify_completion(path / "COMPLETE.json", spec_hash([digest, repeat, test, arm]))
        if marker is None:
            raise RuntimeError(f"Incomplete unit: {path}")
        summary = json.loads((path / "result.json").read_text())
        count, tokens = configuration(test)
        unit_complete(path / "result", arm, test, repeat, spec["concurrency"], count, tokens)
        records = read_rows(path / "result.csv", "question_index" if test == "quality" else "request_id", count)
        if records.keys() != matched_ids.setdefault((repeat, test), records.keys()):
            raise RuntimeError(f"Inputs differ across comparison arms: {path}")
        if test == "quality":
            answers[repeat, arm] = records
            if round(100 * sum(int(r["correct"]) for r in records.values()) / count, 8) != round(summary["accuracy_pct"], 8):
                raise RuntimeError(f"Quality table disagrees with the summary: {path}")
        else:
            if any(int(r["output_tokens"]) != tokens for r in records.values()):
                raise RuntimeError(f"Request-level output length changed: {path}")
        fields = ("accuracy_pct",) if test == "quality" else PERF + EPLB
        row = dict(repeat=repeat, test=test, arm=arm, allocation=marker["allocation"],
                   expert_slots_per_layer=marker["expert_slots_per_layer"],
                   **{k: summary[k] for k in fields if k in summary})
        if test != "quality":
            row.update(wall_s=summary["wall_s"], output_tokens=summary["total_output_tokens"])
        rows[repeat, test, arm] = row
        groups.setdefault((test, arm), []).append(row)

    pooled = {}
    for repeat, test, arm in rows:
        if test != "short" or (repeat, "long", arm) not in rows:
            continue
        a, b = rows[repeat, test, arm], rows[repeat, "long", arm]
        pooled[repeat, arm] = (a["output_tokens"] + b["output_tokens"]) / (a["wall_s"] + b["wall_s"])

    contrasts = []
    for base, arm in CONTRASTS:
        tests = sorted({t for t, a in groups if a == arm and (t, base) in groups})
        for test in tests:
            comparisons = []
            for i in range(spec["repeats"]):
                x, y = rows[i, test, base], rows[i, test, arm]
                pair = {"repeat": i, "same_allocation": same_run(x, y)}
                if test == "quality":
                    pair.update(quality_pair(answers[i, base], answers[i, arm]))
                else:
                    pair["throughput_delta_pct"] = 100 * (y["output_tokens_per_s"] / x["output_tokens_per_s"] - 1)
                    for k in ("p95_ttft_ms", "p95_tpot_ms"):
                        if x[k] is not None and y[k] is not None:
                            pair[k + "_delta"] = y[k] - x[k]
                comparisons.append(pair)
            key = "accuracy_delta_points" if test == "quality" else "throughput_delta_pct"
            contrasts.append(dict(reference=base, candidate=arm, test=test,
                                  delta_all=distribution([r[key] for r in comparisons]),
                                  delta_same_allocation=distribution([r[key] for r in comparisons if r["same_allocation"]]),
                                  repeats=comparisons))
        if (0, base) in pooled and (0, arm) in pooled:
            pairs = []
            for i in range(spec["repeats"]):
                primary = rows[i, "short", base]
                matched = all(same_run(primary, rows[i, variant, a])
                              for variant in ("short", "long") for a in (base, arm))
                pairs.append(dict(repeat=i, same_allocation=matched,
                                  throughput_delta_pct=100 * (pooled[i, arm] / pooled[i, base] - 1)))
            contrasts.append(dict(reference=base, candidate=arm, test="pooled",
                                  delta_all=distribution([r["throughput_delta_pct"] for r in pairs]),
                                  delta_same_allocation=distribution([r["throughput_delta_pct"] for r in pairs if r["same_allocation"]]),
                                  repeats=pairs))

    metrics = {}
    for (test, arm), group in groups.items():
        metrics.setdefault(arm, {})[test] = {
            k: distribution([r.get(k) for r in group]) for k in
            (("accuracy_pct",) if test == "quality" else PERF + EPLB)
        }
    for arm in metrics:
        if (0, arm) in pooled:
            metrics[arm]["pooled"] = {
                "output_tokens_per_s": distribution([pooled[i, arm] for i in range(spec["repeats"])])
            }

    result = dict(study_sha256=digest, suite=spec["suite"], repeats=spec["repeats"],
                  concurrency=spec["concurrency"], reference_inputs=spec["reference_inputs"],
                  by_arm=metrics, contrasts=contrasts, units=list(rows.values()),
                  notes=[
                      "The sample SD is null with fewer than two repeats.",
                      "Same-allocation contrasts are reported separately. Pooled comparisons require both workload pairs on one allocation.",
                      "Throughput for one output token is a first-token request rate. TPOT is unavailable for those runs.",
                  ])
    out = run / "summary"
    atomic_json(out / "report.json", result)
    with (out / "units.csv").open("w", newline="") as stream:
        fields = ["repeat", "test", "arm", "expert_slots_per_layer", *PERF, *EPLB, "accuracy_pct",
                  "wall_s", "output_tokens", "job", "node", "session"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows.values():
            flat = {k: v for k, v in row.items() if k != "allocation"}
            writer.writerow({**flat, **row["allocation"]})
    print("REPORT", out / "report.json", flush=True)
    return result
