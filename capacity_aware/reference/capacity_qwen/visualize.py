"""Offline comparisons of Capacity-Aware Qwen3 pretrained-layer experiments.

Run from the project with:
    python -m capacity_qwen.visualize --inputs results/layer_benchmark.json results/layer_paper.json

Only reads benchmark JSON. Does not load a model, use CUDA, or download anything.
Requires the project's existing matplotlib and numpy dependencies.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
COLORS = {"td": "#2563eb", "ed": "#bd5b16"}
MARKERS = {"td": "o", "ed": "s"}
NATIVE = "#718096"
REFERENCE = "#263244"
PLOT_TITLES = ["实测耗时与波动", "最大专家负载", "相对同模式基线的输出误差",
               "原始 top-k 路由丢弃", "平均每词元专家数", "实测速度与输出误差的权衡"]
CSV_FIELDS = ["mode", "tokens", "method", "gamma", "capacity", "max_load", "cv_load",
              "original_drop_pct", "zero_pct", "mean_experts", "median_ms", "q25_ms", "q75_ms",
              "speedup_reference", "speedup_native", "l2_mode", "l2_qwen", "kept_routes",
              "added_routes", "max_load_ratio_proxy"]


def finite_number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name}: expected finite number >= {minimum}, got {value!r}")
    return float(value)


def close(actual, expected, name):
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"{name}: {actual} != recomputed value {expected}")


def check_row(row, tokens):
    stats = row["stats"]
    if stats["num_tokens"] != tokens or tokens < 1:
        raise ValueError("Inconsistent or nonpositive token count")
    loads = stats["expert_loads"]
    if not loads or len(loads) != stats["num_experts"]:
        raise ValueError("expert_loads does not match num_experts")
    for value in loads:
        finite_number(value, "expert load")
        if int(value) != value:
            raise ValueError("Expert loads must be integers")
    close(sum(loads), stats["kept_routes"], "kept_routes")
    close(max(loads), stats["max_load"], "max_load")
    close(stats["mean_experts_per_token"], sum(loads) / tokens, "mean_experts_per_token")
    capacity = stats["capacity"]
    if capacity is not None and max(loads) > capacity:
        raise ValueError("Expert load exceeds capacity")
    original_count = tokens * stats["top_k"]
    close(stats["original_topk_routes"], original_count, "original_topk_routes")
    close(stats["original_topk_drop_fraction"], stats["original_topk_dropped_routes"] / original_count,
          "original_topk_drop_fraction")
    close(stats["added_routes"], stats["kept_routes"] - stats["original_topk_kept_routes"], "added_routes")
    if row["method"] == "td" and stats["added_routes"] != 0:
        raise ValueError("TD cannot add new routes")
    samples = row["timing"]["samples_ms"]
    if not samples:
        raise ValueError("Timing samples are empty")
    for sample in samples:
        if finite_number(sample, "timing sample") == 0:
            raise ValueError("Timing samples must be positive")
    close(row["timing"]["median_ms"], statistics.median(samples), "median_ms")
    for key in ("relative_l2_vs_qwen", "relative_l2_vs_mode_baseline"):
        finite_number(row[key], key)
    return stats


def baseline(rows, backend):
    found = [r for r in rows if r["method"] == "baseline" and r["backend"] == backend]
    if len(found) != 1:
        raise ValueError(f"Expected one baseline/{backend}, found {len(found)}")
    return found[0]


def summarize(row, native, reference, mode, tokens):
    s = row["stats"]
    samples = row["timing"]["samples_ms"]
    median = statistics.median(samples)
    q25, q75 = np.quantile(samples, [.25, .75]).tolist()
    name = row["method"].upper() if row["method"] != "baseline" else "baseline/" + row["backend"]
    return dict(mode=mode, tokens=tokens, method=name, gamma=row["capacity_factor"], capacity=s["capacity"],
                max_load=s["max_load"], cv_load=s["cv_load"], original_drop_pct=s["original_topk_drop_fraction"] * 100,
                zero_pct=s["zero_expert_fraction"] * 100, mean_experts=s["mean_experts_per_token"],
                median_ms=median, q25_ms=q25, q75_ms=q75,
                speedup_reference=reference["timing"]["median_ms"] / median,
                speedup_native=native["timing"]["median_ms"] / median,
                l2_mode=row["relative_l2_vs_mode_baseline"], l2_qwen=row["relative_l2_vs_qwen"],
                kept_routes=s["kept_routes"], added_routes=s["added_routes"],
                max_load_ratio_proxy=native["stats"]["max_load"] / s["max_load"] if s["max_load"] else None)


def load_inputs(paths):
    groups, notices, identities = [], [], []
    seen = set()
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        meta = data.get("metadata", {})
        if meta.get("experiment") != "pretrained_first_layer_real_text_prefill":
            raise ValueError(f"{path}: requires pretrained first-layer JSON; full-model/smoke PPL is not accepted")
        mode = meta.get("normalization")
        if mode not in ("qwen", "paper"):
            raise ValueError(f"Unsupported normalization {mode!r}")
        identities.append((path, meta))
        for result in data["results"]:
            tokens, rows = result["tokens"], result["rows"]
            key = (mode, tokens)
            if key in seen:
                raise ValueError(f"Duplicate normalization/token pair {key}; compare separate runs separately")
            seen.add(key)
            native, reference = baseline(rows, "transformers_original"), baseline(rows, "reference")
            policies = set()
            for row in rows:
                check_row(row, tokens)
                if row["method"] not in ("baseline", "td", "ed"):
                    raise ValueError(f"Unsupported method {row['method']}")
                if row["method"] != "baseline":
                    finite_number(row["capacity_factor"], "gamma")
                    policy = row["method"], row["capacity_factor"]
                    if policy in policies:
                        raise ValueError(f"Duplicate policy {policy}")
                    policies.add(policy)
                if len(row["timing"]["samples_ms"]) != meta["repeats"]:
                    raise ValueError("Timing sample count does not match metadata.repeats")
                if row["stats"]["num_experts"] != native["stats"]["num_experts"]:
                    raise ValueError("Expert counts differ between policies")
                if row["stats"]["original_expert_loads"] != native["stats"]["original_expert_loads"]:
                    raise ValueError("Policies did not use the same original routes")
            if not policies:
                raise ValueError("No capacity-controlled TD/ED results found")
            groups.append(dict(id=f"{mode}-{tokens}", mode=mode, tokens=tokens, metadata=meta,
                               raw_rows=rows, native=native, reference=reference,
                               rows=[summarize(r, native, reference, mode, tokens) for r in rows]))
    if not groups:
        raise ValueError("No benchmark scenarios")
    first_path, first = identities[0]
    # Hard failures prevent comparing different models, inputs, or precision as one experiment.
    for path, meta in identities[1:]:
        for key in ("model", "revision", "text_sha256", "dtype", "input_policy", "experiment"):
            if not first.get(key) or meta.get(key) != first.get(key):
                raise ValueError(f"Cannot combine {first_path.name} and {path.name}: {key} differs or is missing")
        for key in ("gpu", "torch", "transformers", "cuda", "warmup", "repeats"):
            if meta.get(key) != first.get(key):
                notices.append(f"{key} 在 {first_path.name} 与 {path.name} 之间不同；跨文件耗时不能直接归因于归一化。")
    notices.append("两种归一化在独立运行中测量；跨模式耗时差异可能来自运行波动。")
    return sorted(groups, key=lambda g: (g["mode"] != "qwen", g["tokens"])), notices


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "legend.fontsize": 8.5, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9ca3af", "axes.labelcolor": REFERENCE,
                         "text.color": REFERENCE, "xtick.color": REFERENCE, "ytick.color": REFERENCE,
                         "grid.color": "#dce2e9", "grid.alpha": .6, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})


def grouped(group):
    return {m: sorted([r for r in group["rows"] if r["method"] == m.upper()], key=lambda r: r["gamma"])
            for m in ("td", "ed")}


def curve(ax, xs, ys, method, label=None):
    ax.plot(xs, ys, color=COLORS[method], marker=MARKERS[method], markersize=6,
            markerfacecolor="white" if method == "ed" else COLORS[method],
            linestyle="--" if method == "ed" else "-", linewidth=1.8, label=label or method.upper())


def draw_panel(ax, index, group):
    native, reference = group["native"], group["reference"]
    routes = grouped(group)
    for method, rows in routes.items():
        if not rows:
            continue
        xs = [r["gamma"] for r in rows]
        if index == 0:
            curve(ax, xs, [r["median_ms"] for r in rows], method)
            ax.fill_between(xs, [r["q25_ms"] for r in rows], [r["q75_ms"] for r in rows],
                            color=COLORS[method], alpha=.14, linewidth=0)
        elif index == 1:
            curve(ax, xs, [r["max_load"] for r in rows], method)
        elif index == 2:
            curve(ax, xs, [r["l2_mode"] for r in rows], method)
        elif index == 3:
            curve(ax, xs, [r["original_drop_pct"] for r in rows], method)
        elif index == 4:
            curve(ax, xs, [r["mean_experts"] for r in rows], method)
        else:
            ax.scatter([r["l2_mode"] for r in rows], [r["speedup_reference"] for r in rows],
                       color=COLORS[method], marker=MARKERS[method], label=method.upper(), s=48)
            for r in rows:
                ax.annotate(f"{r['gamma']:g}", (r["l2_mode"], r["speedup_reference"]),
                            xytext=(5, 7 if method == "td" else -12), textcoords="offset points", fontsize=9)
    if index == 0:
        for base, label, color, style in [(reference, "Reference baseline", REFERENCE, ":"),
                                           (native, "Native Qwen baseline", NATIVE, "--")]:
            ax.axhline(base["timing"]["median_ms"], color=color, linestyle=style, linewidth=1.2, label=label)
            q25, q75 = np.quantile(base["timing"]["samples_ms"], [.25, .75])
            ax.axhspan(q25, q75, color=color, alpha=.06, linewidth=0)
        title, ylabel = "Wall time: median and IQR", "Router + MoE MLP time (ms)"
    elif index == 1:
        ax.axhline(native["stats"]["max_load"], color=NATIVE, linestyle=":", label="Original top-k")
        title, ylabel = "Peak expert load (not speedup)", "Routes / busiest expert"
    elif index == 2:
        title, ylabel = "Output perturbation (not accuracy)", "Relative L2 vs mode reference"
    elif index == 3:
        title, ylabel = "Original route loss", "Original top-k routes dropped (%)"
    elif index == 4:
        ax.axhline(native["stats"]["top_k"], color=NATIVE, linestyle=":", label="Original top-k")
        title, ylabel = "Expert work per token", "Retained routes / token"
    else:
        ax.axhline(1, color=NATIVE, linestyle=":", label="Equal wall time")
        title, ylabel = "Observed trade-off; labels = gamma", "Speedup vs reference (x)"
        ax.set_xlabel("Relative L2 vs mode reference")
        ax.margins(x=.2, y=.28)
    if index != 5:
        ax.set_xlabel("Capacity factor gamma")
        gammas = sorted({r["gamma"] for r in group["rows"] if r["gamma"] is not None})
        if len(gammas) <= 8:
            ax.set_xticks(gammas)
        ax.set_ylim(bottom=0)
        ax.margins(x=.08, y=.12)
    ax.set_title(title, loc="left", pad=12)
    ax.set_ylabel(ylabel)
    ax.grid(axis="both", linewidth=.65)
    ax.set_axisbelow(True)
    ax.legend(loc="best", ncol=2 if index == 0 else 1, frameon=False)


def svg_text(fig):
    stream = io.StringIO()
    fig.savefig(stream, format="svg", metadata={"Date": None})
    text = stream.getvalue()
    return text[text.index("<svg"):]


def expert_plot(group, gamma):
    fig, ax = plt.subplots(figsize=(12, 3.8), layout="constrained")
    base = group["native"]["stats"]["expert_loads"]
    candidates = [r for r in group["raw_rows"] if r["method"] in COLORS and r["capacity_factor"] == gamma]
    x = np.arange(len(base))
    count = len(candidates) + 1
    width = .84 / count
    ax.bar(x - .42 + width / 2, base, width=width, color=NATIVE, alpha=.65, label="Original top-k", linewidth=0)
    capacities = set()
    for i, row in enumerate(candidates, 1):
        ax.bar(x - .42 + width * (i + .5), row["stats"]["expert_loads"], width=width,
               color=COLORS[row["method"]], label=row["method"].upper(), linewidth=0)
        if row["stats"]["capacity"] is not None:
            capacities.add(row["stats"]["capacity"])
    for capacity in sorted(capacities):
        ax.axhline(capacity, color=REFERENCE, linestyle="--", linewidth=1.1, label=f"Capacity C = {capacity}")
    peak = max([1, *base, *capacities,
                *(load for row in candidates for load in row["stats"]["expert_loads"])])
    ax.set(xlabel="Expert ID (same ID alignment; not sorted)", ylabel="Retained token-to-expert routes",
           title=f"{group['mode']} | {group['tokens']} tokens | gamma = {gamma:g}", xlim=(-1, len(base)), ylim=(0, peak * 1.15))
    ax.grid(axis="y", linewidth=.65)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=False)
    return fig


def render_group(group, output):
    folder = output / "figures" / group["id"]
    folder.mkdir(parents=True, exist_ok=True)
    plots = []
    for index, title in enumerate(PLOT_TITLES):
        fig, ax = plt.subplots(figsize=(6.4, 4.1), layout="constrained")
        draw_panel(ax, index, group)
        svg = svg_text(fig)
        (folder / f"panel_{index + 1}.svg").write_text(svg, encoding="utf-8")
        plots.append({"title": title, "svg": svg})
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained")
    for index, ax in enumerate(axes.flat):
        draw_panel(ax, index, group)
    fig.suptitle(f"Qwen3-30B-A3B pretrained layer 0 | {group['mode']} normalization | {group['tokens']} tokens", fontsize=15)
    fig.savefig(folder / "overview.png", dpi=160)
    fig.savefig(folder / "overview.svg", metadata={"Date": None})
    plt.close(fig)
    details = []
    for gamma in sorted({r["gamma"] for r in group["rows"] if r["gamma"] is not None}):
        fig = expert_plot(group, gamma)
        svg = svg_text(fig)
        (folder / f"experts_gamma_{gamma:g}.svg").write_text(svg, encoding="utf-8")
        plt.close(fig)
        details.append({"gamma": gamma, "svg": svg,
                        "rows": [r for r in group["rows"] if r["gamma"] is None or r["gamma"] == gamma]})
    return {k: group[k] for k in ("id", "mode", "tokens", "metadata", "rows")} | {"plots": plots, "gamma_details": details}


def build(paths, output):
    groups, notices = load_inputs(paths)
    template_path = Path(__file__).with_name("visualize_template.html")
    template = template_path.read_text(encoding="utf-8")
    if template.count("__CAPACITY_DATA__") != 1:
        raise ValueError("HTML template must contain exactly one __CAPACITY_DATA__ placeholder")
    setup_style()
    output.mkdir(parents=True, exist_ok=True)
    scenarios = [render_group(group, output) for group in groups]
    data = {"scenarios": scenarios, "warnings": notices}
    # Protect script boundaries even if source metadata includes HTML characters.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    (output / "index.html").write_text(template.replace("__CAPACITY_DATA__", payload), encoding="utf-8")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for scenario in scenarios:
            writer.writerows(scenario["rows"])
    summary = {"inputs": [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
               "groups": [{"id": s["id"], "rows": s["rows"]} for s in scenarios], "warnings": notices,
               "speedup_definition": "reference median wall time / method median wall time",
               "timing_interval": "25th to 75th sample percentiles (IQR); not a confidence interval",
               "output_error": "relative L2 of one MoE branch; not accuracy or full-model quality",
               "max_load_ratio_proxy": "load reduction only; not measured speedup"}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Dashboard: {(output / 'index.html').resolve()}")
    print(f"CSV: {(output / 'comparison.csv').resolve()}")
    print(f"Figures: {(output / 'figures').resolve()}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", default=[ROOT / "results" / "layer_benchmark.json", ROOT / "results" / "layer_paper.json"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "visualization")
    args = parser.parse_args(argv)
    try:
        build(args.inputs, args.output)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Visualization failed: {exc}\n")


if __name__ == "__main__":
    main()
