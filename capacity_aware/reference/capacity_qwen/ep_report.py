"""Export expert-parallel benchmark results to PNG/SVG, CSV and summary JSON.

Only accepts the expert_parallel_prefill schema from capacity_qwen.ep_bench.
No model loading, CUDA, distributed initialization or network access occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"td": "#2166bd", "ed": "#bc5c16"}
MARKERS = {"td": "o", "ed": "s"}
CSV_FIELDS = ["scope", "pretrained", "world_size", "normalization", "tokens_per_rank", "global_tokens",
              "layer_count", "layer_token_count", "method", "gamma", "row_normalization",
              "critical_rank_median_ms", "critical_rank_q25_ms", "critical_rank_q75_ms",
              "speedup_vs_ep_reference", "relative_l2_vs_mode_baseline", "relative_l2_vs_native_weights",
              "remote_payload_bytes", "remote_payload_mib", "dispatch_payload_bytes", "return_payload_bytes",
              "remote_routes_across_layers", "mean_experts_per_token_weighted", "original_topk_drop_fraction_weighted",
              "zero_expert_fraction_weighted", "max_expert_load_any_layer"]


def number(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{label}: expected a finite value >= {minimum}, got {value!r}")
    return float(value)


def equal(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"{label}: stored value {actual} differs from recomputed {expected}")


def summarize_row(row, meta, group, reference_ms):
    timing = row["timing"]
    samples, rank_samples = timing["samples_ms"], timing["per_rank_samples_ms"]
    world = meta["world_size"]
    if not samples or len(rank_samples) != world or any(len(v) != len(samples) for v in rank_samples):
        raise ValueError("Missing or inconsistent per-rank timing samples")
    if len(samples) != meta["repeats"]:
        raise ValueError("Timing repeats differ from metadata")
    for sample in [*samples, *(v for rank in rank_samples for v in rank)]:
        if number(sample, "timing sample") == 0:
            raise ValueError("Timing samples must be positive")
    for index, sample in enumerate(samples):
        equal(sample, max(values[index] for values in rank_samples), "critical-rank sample")
    median = statistics.median(samples)
    equal(timing["median_ms"], median, "timing median")
    speedup = reference_ms / median
    equal(row["speedup_vs_ep_reference"], speedup, "speedup_vs_ep_reference")
    for field in ("relative_l2_vs_mode_baseline", "relative_l2_vs_native_weights"):
        number(row[field], field)
    layers = row["routing"]["layers"]
    if not layers or len({layer["layer"] for layer in layers}) != len(layers):
        raise ValueError("Expected nonempty, uniquely named routing layers")
    if meta["scope"] == "layer" and len(layers) != 1:
        raise ValueError("Layer scope must contain one captured MoE layer")
    layer_tokens = 0
    dispatch, returned, remote = 0, 0, 0
    weighted_experts = weighted_drop = weighted_zero = 0.0
    peak = 0
    for layer in layers:
        tokens = number(layer["total_tokens"], "layer total_tokens")
        if tokens <= 0:
            raise ValueError("A plotted benchmark layer must contain tokens")
        equal(tokens, group["global_tokens"], "layer total_tokens/global_tokens")
        layer_tokens += int(tokens)
        if number(layer["added_remote_routes"], "added_remote_routes") != 0:
            raise ValueError("ED locality invariant violated: added remote routes are nonzero")
        loads = layer["executed_expert_loads"]
        if not loads:
            raise ValueError("Missing executed expert loads")
        for value in loads:
            number(value, "executed expert load")
        mean_experts = number(layer["mean_experts_per_token"], "mean_experts_per_token")
        equal(sum(loads) / tokens, mean_experts, "mean_experts_per_token")
        equal(max(loads), layer["max_expert_load"], "max_expert_load")
        bound = layer["aggregate_expert_capacity_bound"]
        if bound is not None and max(loads) > bound:
            raise ValueError("Executed expert load exceeds the aggregate source-capacity bound")
        fractions = [number(layer[field], field) for field in ("original_topk_drop_fraction", "zero_expert_fraction")]
        if any(value > 1 for value in fractions):
            raise ValueError("Routing fractions must be <= 1")
        weighted_experts += tokens * mean_experts
        weighted_drop += tokens * fractions[0]
        weighted_zero += tokens * fractions[1]
        # Summing each source's send payload once, across all captured layers.
        # Receive payload and local routes are deliberately not counted again.
        dispatch += number(layer["dispatch_payload_bytes"], "dispatch_payload_bytes")
        returned += number(layer["return_payload_bytes"], "return_payload_bytes")
        remote += number(layer["remote_routes"], "remote_routes")
        peak = max(peak, max(loads))
    q25, q75 = np.quantile(samples, [.25, .75]).tolist()
    return {"scope": meta["scope"], "pretrained": meta["pretrained"], "world_size": world,
            "normalization": meta["normalization"], "tokens_per_rank": group["tokens_per_rank"],
            "global_tokens": group["global_tokens"], "layer_count": len(layers), "layer_token_count": layer_tokens,
            "method": row["method"], "gamma": row["gamma"], "row_normalization": row["normalization"],
            "critical_rank_median_ms": median, "critical_rank_q25_ms": q25, "critical_rank_q75_ms": q75,
            "speedup_vs_ep_reference": speedup,
            "relative_l2_vs_mode_baseline": row["relative_l2_vs_mode_baseline"],
            "relative_l2_vs_native_weights": row["relative_l2_vs_native_weights"],
            "remote_payload_bytes": int(dispatch + returned), "remote_payload_mib": (dispatch + returned) / 2**20,
            "dispatch_payload_bytes": int(dispatch), "return_payload_bytes": int(returned),
            "remote_routes_across_layers": int(remote), "mean_experts_per_token_weighted": weighted_experts / layer_tokens,
            "original_topk_drop_fraction_weighted": weighted_drop / layer_tokens,
            "zero_expert_fraction_weighted": weighted_zero / layer_tokens,
            "max_expert_load_any_layer": peak}


def summarize(data):
    meta = data.get("metadata", {})
    if data.get("schema_version") != 1 or meta.get("experiment") != "expert_parallel_prefill":
        raise ValueError("This report only accepts ep_bench expert_parallel_prefill schema v1; single-GPU results are not interchangeable")
    if meta.get("scope") not in ("layer", "full") or meta.get("normalization") not in ("qwen", "paper"):
        raise ValueError("Unsupported scope or normalization")
    if not isinstance(meta.get("pretrained"), bool):
        raise ValueError("metadata.pretrained must explicitly identify pretrained versus smoke results")
    world = meta.get("world_size")
    if isinstance(world, bool) or not isinstance(world, int) or world < 1:
        raise ValueError("Invalid world_size")
    groups = []
    seen = set()
    for group in data["results"]:
        count = group["tokens_per_rank"]
        if number(count, "tokens_per_rank") <= 0 or count in seen:
            raise ValueError("Token groups must be positive and unique")
        seen.add(count)
        equal(group["global_tokens"], world * count, "global_tokens")
        references = [row for row in group["rows"] if row["method"] == "baseline" and row["gamma"] is None]
        if len(references) != 1 or references[0]["normalization"] != meta["normalization"]:
            raise ValueError("Exactly one same-normalization EP baseline is required")
        reference_ms = number(references[0]["timing"]["median_ms"], "reference median")
        if reference_ms == 0:
            raise ValueError("Baseline time must be positive")
        policies = set()
        for row in group["rows"]:
            if row["method"] not in ("baseline", "native_weights_baseline", "td", "ed"):
                raise ValueError(f"Unsupported method: {row['method']}")
            key = (row["method"], row["gamma"])
            if key in policies:
                raise ValueError(f"Duplicate policy {key}")
            policies.add(key)
            if row["method"] in COLORS:
                number(row["gamma"], "gamma")
        rows = [summarize_row(row, meta, group, reference_ms) for row in group["rows"]]
        layer_counts = {row["layer_count"] for row in rows}
        if len(layer_counts) != 1:
            raise ValueError("Captured layer counts differ across policies")
        groups.append({"tokens_per_rank": count, "global_tokens": group["global_tokens"],
                       "layer_count": rows[0]["layer_count"], "rows": rows})
    if not groups:
        raise ValueError("No token groups found")
    return groups


def draw(group, meta, directory):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "legend.fontsize": 9, "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "grid.alpha": .25})
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained")
    output_label = "MoE branch" if meta["scope"] == "layer" else "final-position logits"
    fields = [("critical_rank_median_ms", 1, "Slowest rank per repetition: median + IQR", "Wall time (ms)"),
              ("speedup_vs_ep_reference", 1, "Measured speedup vs same EP baseline", "Reference time / method time (x)"),
              ("relative_l2_vs_mode_baseline", 1, f"Output perturbation: {output_label}", "Relative L2 vs mode baseline"),
              ("remote_payload_mib", 1, "Remote payload: sum over ranks and layers", "Dispatch + return payload (MiB / forward)"),
              ("mean_experts_per_token_weighted", 1, "Expert work: weighted across layer tokens", "Retained routes / layer-token"),
              ("original_topk_drop_fraction_weighted", 100, "Original top-k route loss", "Dropped original routes (%)")]
    reference = next(row for row in group["rows"] if row["method"] == "baseline")
    gammas = sorted({row["gamma"] for row in group["rows"] if row["method"] in COLORS})
    for index, (ax, (field, scale, title, ylabel)) in enumerate(zip(axes.flat, fields, strict=True)):
        for method in ("td", "ed"):
            rows = sorted([row for row in group["rows"] if row["method"] == method], key=lambda row: row["gamma"])
            if not rows:
                continue
            xs = [row["gamma"] for row in rows]
            ax.plot(xs, [row[field] * scale for row in rows], color=COLORS[method], marker=MARKERS[method],
                    markerfacecolor="white" if method == "ed" else COLORS[method],
                    linestyle="--" if method == "ed" else "-", label=method.upper(), linewidth=1.8)
            if index == 0:
                ax.fill_between(xs, [row["critical_rank_q25_ms"] for row in rows],
                                [row["critical_rank_q75_ms"] for row in rows], color=COLORS[method], alpha=.14, linewidth=0)
        ax.axhline(reference[field] * scale, color="#64748b", linestyle=":", label="EP reference")
        if index == 0:
            ax.axhspan(reference["critical_rank_q25_ms"], reference["critical_rank_q75_ms"], color="#64748b", alpha=.08, linewidth=0)
        ax.set(title=title, xlabel="Capacity factor gamma", ylabel=ylabel)
        if len(gammas) <= 8:
            ax.set_xticks(gammas)
        ax.set_ylim(bottom=0)
        ax.grid(linewidth=.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
    status = "PRETRAINED" if meta["pretrained"] else "SMOKE: RANDOM MODEL, NOT PRETRAINED"
    fig.suptitle(f"EP{meta['world_size']} | {meta['scope']} | {meta['normalization']} | "
                 f"{group['tokens_per_rank']} tokens/rank ({group['global_tokens']} total) | "
                 f"{group['layer_count']} MoE layers\n{status}", fontsize=14)
    fig.supxlabel("IQR = sample variability, not confidence interval. Payload excludes count exchanges/protocol overhead. Output L2 is not accuracy or PPL.", fontsize=10)
    name = f"ep{meta['world_size']}_{meta['scope']}_{meta['normalization']}_{group['tokens_per_rank']}t"
    fig.savefig(directory / f"{name}.png", dpi=160)
    fig.savefig(directory / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def render(input_path, output):
    data = json.loads(input_path.read_text(encoding="utf-8-sig"))
    groups = summarize(data)
    meta = data["metadata"]
    output.mkdir(parents=True, exist_ok=True)
    for group in groups:
        draw(group, meta, output)
    with (output / "ep_comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for group in groups:
            writer.writerows(group["rows"])
    summary = {"input": str(input_path.resolve()), "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
               "metadata": meta, "results": groups,
               "metric_definitions": {
                   "timing": "Maximum rank elapsed time for each synchronized repetition; median and sample IQR thereafter.",
                   "speedup": "Same-normalization EP baseline median / method median; not a load proxy.",
                   "payload": "Sum over all captured layers of dispatch_payload_bytes + return_payload_bytes. Counts exchange, protocol overhead, and capture all-gathers excluded. This is logical payload, not measured link traffic.",
                   "weighted_means": "Layer-level fractions and experts/token weighted by each layer's total_tokens; each layer-token counts once.",
                   "scope_full": "Output L2 compares final-position full-model logits; no PPL or task accuracy.",
                   "scope_layer": "Output L2 compares first-layer MoE branch; excludes attention preparation from latency.",
                   "smoke": "pretrained=false means random tiny model; correctness only, not pretrained quality or speed results."}}
    (output / "ep_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"EP report: {output.resolve()}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON produced by capacity_qwen.ep_bench")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to <input-stem>_plots")
    args = parser.parse_args(argv)
    destination = args.output or args.input.with_name(args.input.stem + "_plots")
    try:
        render(args.input, destination)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"EP report failed: {exc}\n")


if __name__ == "__main__":
    main()
