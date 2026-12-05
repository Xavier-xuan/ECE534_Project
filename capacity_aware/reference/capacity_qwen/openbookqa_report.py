"""Validate and visualize paired OpenBookQA label-classification results.

This is the project's zero-shot Qwen chat label protocol, not lm-eval's
continuation-likelihood acc/acc_norm protocol. No GPU or model is needed.
"""
from __future__ import annotations

import argparse
import base64
import csv
from html import escape
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = ("A", "B", "C", "D")
COLORS = {"baseline": "#3864ab", "ed": "#c36423", "td": "#398269", "ed_global": "#7657a6", "ed_budget": "#ba3567", "ed_global_packed": "#257c96"}
BOOTSTRAP_SEED = 2026
BOOTSTRAP_RESAMPLES = 2000
CSV_FIELDS = ["method", "gamma", "num_questions", "correct", "accuracy", "accuracy_ci_low",
              "accuracy_ci_high", "delta_pp", "delta_ci_low_pp", "delta_ci_high_pp", "gains", "losses",
              "both_correct", "both_wrong", "prediction_changes", "mcnemar_exact_p", "total_ms",
              "median_batch_ms", "questions_per_second", "speedup_vs_baseline", "peak_memory_allocated_gib",
              "batch_size_per_rank", "timing_repeats", "num_batches", "real_tokens_per_rank_batch_min",
              "real_tokens_per_rank_batch_mean", "real_tokens_per_rank_batch_max", "padding_tokens_total",
              "repeat_prediction_disagreements"]


def number(value, label, minimum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite numeric data")
    if (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"Invalid {label}")
    return float(value)


def integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _finite_tree(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Input contains NaN or infinity")
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _finite_tree(item)


def wilson_interval(correct, count):
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    integer(correct, "correct")
    integer(count, "count", 1)
    if correct > count:
        raise ValueError("correct cannot exceed count")
    z = 1.959963984540054
    p = correct / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def paired_interval(differences):
    """Percentile question bootstrap of paired correctness delta, in pp.

    Resample a question's baseline and alternative outcome together. This does
    not estimate timing uncertainty or account for dataset/train contamination.
    """
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or differences.size == 0 or not np.isin(differences, [-1, 0, 1]).all():
        raise ValueError("Need nonempty paired correctness differences in {-1,0,1}")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_RESAMPLES, 100):
        stop = min(start + 100, BOOTSTRAP_RESAMPLES)
        indices = rng.integers(0, differences.size, size=(stop - start, differences.size))
        samples[start:stop] = differences[indices].mean(axis=1) * 100
    return tuple(float(value) for value in np.quantile(samples, [.025, .975]))


def exact_mcnemar(gains, losses):
    """Two-sided exact binomial test on discordant paired answers."""
    integer(gains, "gains")
    integer(losses, "losses")
    discordant = gains + losses
    if not discordant:
        return 1.0
    return min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(gains, losses) + 1)) / 2**discordant)


def _prediction(row, world, groups):
    if not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("Prediction id must be nonempty text")
    integer(row["index"], "index")
    rank = integer(row["rank"], "rank")
    group = integer(row["group"], "group")
    if rank >= world or group >= groups:
        raise ValueError("Prediction rank/group outside the measured batch")
    if not isinstance(row["question"], str) or not row["question"]:
        raise ValueError("Question must be nonempty text")
    choices = row["choices"]
    if not isinstance(choices, list) or len(choices) != 4:
        raise ValueError("Expected four choices")
    if [c.get("label") for c in choices] != list(LABELS):
        raise ValueError("Choices must be ordered A, B, C, D")
    if any(not isinstance(c.get("text"), str) or not c["text"] for c in choices):
        raise ValueError("Choices must have nonempty text")
    if row["answer_key"] not in LABELS or row["predicted_label"] not in LABELS:
        raise ValueError("Answers must be A, B, C or D")
    if not isinstance(row["correct"], bool) or row["correct"] != (row["answer_key"] == row["predicted_label"]):
        raise ValueError("correct disagrees with predicted_label and answer_key")
    logits, probabilities = row["label_logits"], row["label_probs"]
    if not isinstance(logits, list) or len(logits) != 4 or not isinstance(probabilities, list) or len(probabilities) != 4:
        raise ValueError("Need four label logits and conditional probabilities")
    for value in logits:
        number(value, "label logit")
    for value in probabilities:
        number(value, "label probability", minimum=0)
        if value > 1:
            raise ValueError("Probability exceeds one")
    if row["predicted_label"] != LABELS[max(range(4), key=lambda i: logits[i])]:
        raise ValueError("predicted_label must be the label-logit argmax")
    weights = [math.exp(value - max(logits)) for value in logits]
    total = sum(weights)
    if any(not math.isclose(p, w / total, rel_tol=2e-5, abs_tol=2e-6)
           for p, w in zip(probabilities, weights, strict=True)):
        raise ValueError("label_probs must be softmax of label_logits conditioned on A/B/C/D")


def _equal(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(label)


def _timing(timing, count, world, groups, repeats):
    """Validate median(max rank) without replacing it with max(median rank)."""
    if integer(timing["num_questions"], "timing.num_questions", 1) != count:
        raise ValueError("Timing question count does not match predictions")
    if "num_batches" in timing and integer(timing["num_batches"], "timing.num_batches", 1) != groups:
        raise ValueError("Timing batch count does not match assignment")
    critical, by_rank = timing["critical_batch_ms"], timing["per_rank_batch_ms"]
    if not isinstance(critical, list) or len(critical) != groups:
        raise ValueError("Expected one critical timing per group")
    if not isinstance(by_rank, list) or len(by_rank) != world or any(not isinstance(r, list) or len(r) != groups for r in by_rank):
        raise ValueError("Need timing arrays for every rank and group")
    for value in critical:
        number(value, "critical timing", positive=True)
    for rank_times in by_rank:
        for value in rank_times:
            number(value, "rank timing", positive=True)
    has_repeats = "per_rank_repeat_ms" in timing or "critical_repeat_ms" in timing
    if not has_repeats:
        if repeats != 1:
            raise ValueError("Repeated timing requires per-rank repeat samples")
        for i, value in enumerate(critical):
            _equal(value, max(rank_times[i] for rank_times in by_rank),
                   "Critical timing must equal the slowest rank in each batch")
        return critical
    rank_repeats, critical_repeats = timing.get("per_rank_repeat_ms"), timing.get("critical_repeat_ms")
    if (not isinstance(rank_repeats, list) or len(rank_repeats) != world
            or any(not isinstance(rank, list) or len(rank) != groups for rank in rank_repeats)
            or any(not isinstance(batch, list) or len(batch) != repeats for rank in rank_repeats for batch in rank)):
        raise ValueError("Need repeat samples for every rank, group and repeat")
    if (not isinstance(critical_repeats, list) or len(critical_repeats) != groups
            or any(not isinstance(batch, list) or len(batch) != repeats for batch in critical_repeats)):
        raise ValueError("Need critical samples for every group and repeat")
    for rank, rank_groups in enumerate(rank_repeats):
        for group, samples in enumerate(rank_groups):
            for value in samples:
                number(value, "rank repeat timing", positive=True)
            _equal(by_rank[rank][group], statistics.median(samples),
                   "Per-rank batch timing must be the median of its repeats")
    for group, samples in enumerate(critical_repeats):
        for repeat, value in enumerate(samples):
            number(value, "critical repeat timing", positive=True)
            _equal(value, max(rank_repeats[rank][group][repeat] for rank in range(world)),
                   "Critical repeat timing must equal the slowest rank in that repeat")
        _equal(critical[group], statistics.median(samples),
               "Critical batch timing must be the median of per-repeat rank maxima")
    return critical


def _batch_workloads(meta, predictions, count, world, groups, batch_size, strict):
    """Check real token counts independently of padded attention tensor sizes."""
    by_index = {p["index"]: p for p in predictions}
    workloads = meta.get("batch_workloads")
    if workloads is None:
        if strict:
            raise ValueError("Batched evaluation requires batch_workloads")
        return {"real_tokens_per_rank_batch_min": None, "real_tokens_per_rank_batch_mean": None,
                "real_tokens_per_rank_batch_max": None, "padding_tokens_total": None,
                "moe_padding_excluded": None, "recorded": False}
    if meta.get("moe_padding_excluded") is not True:
        raise ValueError("Batched evaluation must explicitly exclude padding from MoE capacity")
    if not isinstance(workloads, list) or len(workloads) != groups:
        raise ValueError("batch_workloads must contain every group")
    tokens, padding_total = [], 0
    for group, entry in enumerate(workloads):
        if integer(entry.get("group"), "workload group") != group:
            raise ValueError("Workload groups must be ordered")
        ranks = entry.get("ranks")
        if not isinstance(ranks, list) or len(ranks) != world:
            raise ValueError("Workload group must contain every rank")
        for rank, workload in enumerate(ranks):
            if integer(workload.get("rank"), "workload rank") != rank:
                raise ValueError("Workload ranks must be ordered")
            expected = [group * world * batch_size + slot * world + rank
                        for slot in range(batch_size) if group * world * batch_size + slot * world + rank < count]
            indices = workload.get("indices")
            if not isinstance(indices, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in indices) or indices != expected:
                raise ValueError("Workload indices disagree with deterministic batch assignment")
            questions = integer(workload.get("real_questions"), "real_questions")
            if questions != len(expected):
                raise ValueError("Workload question count differs from indices")
            lengths = [integer(by_index[index].get("prompt_tokens"), "prompt_tokens", 1) for index in expected]
            real_tokens = integer(workload.get("real_tokens"), "real_tokens")
            if real_tokens != sum(lengths):
                raise ValueError("Workload real_tokens must equal unpadded prompt token counts")
            batch_rows = integer(workload.get("batch_rows"), "batch_rows", 1)
            sequence = integer(workload.get("sequence_length"), "sequence_length", 1)
            slots = integer(workload.get("input_slots"), "input_slots", 1)
            padding = integer(workload.get("padded_tokens"), "padded_tokens")
            if not max(1, questions) <= batch_rows <= batch_size or sequence < max(lengths, default=1):
                raise ValueError("Workload tensor shape cannot contain its real questions")
            if slots != batch_rows * sequence or padding != slots - real_tokens:
                raise ValueError("Workload padding must equal input slots minus real tokens")
            if not isinstance(workload.get("service_only"), bool) or workload["service_only"] != (questions == 0):
                raise ValueError("Workload service_only flag disagrees with real question count")
            tokens.append(real_tokens)
            padding_total += padding
    return {"real_tokens_per_rank_batch_min": min(tokens),
            "real_tokens_per_rank_batch_mean": statistics.mean(tokens),
            "real_tokens_per_rank_batch_max": max(tokens), "padding_tokens_total": padding_total,
            "moe_padding_excluded": True, "recorded": True}


def summarize(data):
    """Recompute all scores from question-level predictions and paired timings."""
    _finite_tree(data)
    meta = data.get("metadata", {})
    if data.get("schema_version") != 1 or meta.get("experiment") != "expert_parallel_openbookqa":
        raise ValueError("Expected expert_parallel_openbookqa schema v1")
    if "completed" in meta and meta["completed"] is not True:
        raise ValueError("Evaluation is incomplete; wait for all requested policies before reporting")
    if meta.get("protocol") != "zero_shot_chat_label_logprob_v1" or meta.get("normalization") != "qwen":
        raise ValueError("Unsupported scoring protocol or normalization")
    if not isinstance(meta.get("pretrained"), bool):
        raise ValueError("pretrained must explicitly distinguish a real checkpoint from smoke")
    world = integer(meta.get("world_size"), "world_size", 1)
    if not isinstance(meta.get("model"), str):
        raise ValueError("model must be text")
    dataset = meta.get("dataset", {})
    if dataset.get("name") != "OpenBookQA" or dataset.get("split") not in ("validation", "test"):
        raise ValueError("Expected OpenBookQA validation/test")
    count = integer(dataset.get("num_examples"), "num_examples", 1)
    full_count = integer(dataset.get("full_split_size"), "full_split_size", 1)
    if count > full_count:
        raise ValueError("Subset count exceeds complete split")
    for field in ("revision", "sha256"):
        if not isinstance(dataset.get(field), str) or not dataset[field]:
            raise ValueError(f"Dataset {field} provenance is required")
    batch_size = integer(meta.get("batch_size_per_rank", 1), "batch_size_per_rank", 1)
    repeats = integer(meta.get("timing_repeats", 1), "timing_repeats", 1)
    strict_batch = any(key in meta for key in ("batch_size_per_rank", "batch_workloads", "timing_repeats"))
    groups = math.ceil(count / (world * batch_size))
    results = data.get("results", [])
    if not isinstance(results, list) or len(results) < 2:
        raise ValueError("Need baseline and at least one alternative")
    seen, validated = set(), []
    baseline = None
    for result in results:
        method, gamma = result["method"], result["gamma"]
        if method not in COLORS:
            raise ValueError("Unknown method")
        if method == "baseline":
            if gamma is not None:
                raise ValueError("Baseline gamma must be null")
        else:
            number(gamma, "gamma", minimum=0)
        key = (method, gamma)
        if key in seen:
            raise ValueError("Duplicate method/gamma result")
        seen.add(key)
        predictions = result["predictions"]
        if not isinstance(predictions, list) or len(predictions) != count:
            raise ValueError("Each policy must contain exactly num_examples predictions")
        ids, indices, slots = set(), set(), set()
        for prediction in predictions:
            _prediction(prediction, world, groups)
            slot = integer(prediction.get("batch_slot") if strict_batch else prediction.get("batch_slot", 0), "batch_slot")
            if slot >= batch_size:
                raise ValueError("Prediction batch_slot exceeds batch_size_per_rank")
            key = (prediction["group"], prediction["rank"], slot)
            if prediction["id"] in ids or prediction["index"] in indices or key in slots:
                raise ValueError("Duplicate question ID, dataset index, or rank/group slot")
            ids.add(prediction["id"])
            indices.add(prediction["index"])
            slots.add(key)
            if strict_batch:
                expected = prediction["group"] * world * batch_size + slot * world + prediction["rank"]
                if prediction["index"] != expected:
                    raise ValueError("Prediction index differs from deterministic batch assignment")
                integer(prediction.get("prompt_tokens"), "prompt_tokens", 1)
                if not isinstance(prediction.get("prompt_token_sha256"), str) or not prediction["prompt_token_sha256"]:
                    raise ValueError("Batched predictions require prompt token hashes")
        if [p["index"] for p in predictions] != list(range(count)):
            raise ValueError("Predictions must cover each dataset index exactly once in order")
        if {p["group"] for p in predictions} != set(range(groups)):
            raise ValueError("Predictions must cover every timing group")
        timing = result["timing"]
        critical = _timing(timing, count, world, groups, repeats)
        disagreements = integer(result.get("repeat_prediction_disagreements", 0), "repeat_prediction_disagreements")
        if disagreements > count * (repeats - 1):
            raise ValueError("repeat_prediction_disagreements exceeds the number of later-repeat predictions")
        memory = number(result["peak_memory_allocated_gib"], "peak memory", minimum=0)
        correct = sum(p["correct"] for p in predictions)
        ci = wilson_interval(correct, count)
        row = {"method": method, "gamma": gamma, "num_questions": count, "correct": correct,
               "accuracy": correct / count, "accuracy_ci_low": ci[0], "accuracy_ci_high": ci[1],
               "total_ms": sum(critical), "median_batch_ms": statistics.median(critical),
               "questions_per_second": count * 1000 / sum(critical), "peak_memory_allocated_gib": memory,
               "batch_size_per_rank": batch_size, "timing_repeats": repeats, "num_batches": groups,
               "repeat_prediction_disagreements": disagreements}
        validated.append((result, row))
        if method == "baseline":
            baseline = (result, row)
    if baseline is None:
        raise ValueError("Exactly one baseline is required")
    reference, reference_row = baseline
    workloads = _batch_workloads(meta, reference["predictions"], count, world, groups, batch_size, strict_batch)
    comparisons = []
    for result, row in validated:
        gains = losses = both_correct = both_wrong = changes = 0
        differences = []
        for original, alternative in zip(reference["predictions"], result["predictions"], strict=True):
            for field in ("id", "index", "rank", "group", "question", "choices", "answer_key"):
                if original[field] != alternative[field]:
                    raise ValueError(f"Policies must have identical ordered questions and assignment: {field}")
            if original.get("batch_slot", 0) != alternative.get("batch_slot", 0):
                raise ValueError("Policies must have identical batch slots")
            if original.get("prompt_token_sha256") != alternative.get("prompt_token_sha256"):
                raise ValueError("Paired prompt token hashes differ")
            if original.get("prompt_tokens") != alternative.get("prompt_tokens"):
                raise ValueError("Paired prompt token counts differ")
            b, a = original["correct"], alternative["correct"]
            differences.append(int(a) - int(b))
            gains += int(a and not b)
            losses += int(b and not a)
            both_correct += int(a and b)
            both_wrong += int(not a and not b)
            changes += int(original["predicted_label"] != alternative["predicted_label"])
        ci_low, ci_high = paired_interval(differences)
        row.update(delta_pp=100 * sum(differences) / count, delta_ci_low_pp=ci_low, delta_ci_high_pp=ci_high,
                   gains=gains, losses=losses, both_correct=both_correct, both_wrong=both_wrong,
                   prediction_changes=changes, mcnemar_exact_p=exact_mcnemar(gains, losses),
                   speedup_vs_baseline=reference_row["total_ms"] / row["total_ms"])
        row.update({field: workloads[field] for field in ("real_tokens_per_rank_batch_min", "real_tokens_per_rank_batch_mean",
                                                         "real_tokens_per_rank_batch_max", "padding_tokens_total")})
        comparisons.append(row)
    return {"schema_version": 1, "metadata": meta, "is_subset": count < full_count,
            "batching": {"batch_size_per_rank": batch_size, "timing_repeats": repeats, "num_batches": groups, **workloads},
            "timing_definition": "For each batch and repeat take max rank elapsed time, then median across repeats for that batch. Sum batch medians for one dataset sweep estimate; repeated measurements do not multiply the question count.",
            "accuracy_interval": "95% Wilson score interval; question-sampling uncertainty, not timing uncertainty",
            "paired_interval": {"method": "paired question percentile bootstrap", "confidence": .95,
                                "seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES},
            "mcnemar": "Exact two-sided binomial test on discordant answers; descriptive, no multiple-comparison correction",
            "limitations": ["This zero-shot Qwen chat A/B/C/D label protocol is not lm-eval acc_norm or a direct reproduction of a paper table.",
                            "Conditional label probabilities are normalized only over A/B/C/D, not calibrated correctness confidence.",
                            "Time sums each batch's median of per-repeat rank maxima; it excludes model/data loading, tokenization, reporting and warmup.",
                            "A partly filled final group still includes service-only rank time; padded slots do not enter the question count or new batched MoE capacity.",
                            "Accuracy counts one prediction per unique question from the first measured repeat. Repeated timing is not additional accuracy evidence or independent-job replication.",
                            "Batching changes which real tokens compete for TD/ED capacity. Compare policies within the same fixed batches; accuracy need not match one-question routing.",
                            "Select gamma on validation, then report held-out test results. Fixed method order and within-job repeats do not establish independent-job timing stability.",
                            "Intervals do not capture prompt design, expert-rank allocation, dataset contamination or run-to-run systems variability."],
            "comparisons": comparisons}


def _name(row):
    if row["method"] == "baseline":
        return "Baseline"
    label = {"ed": "Local ED", "ed_global": "Global ED", "ed_budget": "Budget ED", "td": "TD",
             "ed_global_packed": "Packed Global ED"}[row["method"]]
    return f"{label} γ={row['gamma']:g}"


def draw(summary, directory):
    rows, meta = summary["comparisons"], summary["metadata"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    x = np.arange(len(rows))
    colors, names = [COLORS[r["method"]] for r in rows], [_name(r) for r in rows]
    accuracies = np.array([r["accuracy"] * 100 for r in rows])
    axes[0, 0].bar(x, accuracies, color=colors)
    axes[0, 0].errorbar(x, accuracies, yerr=[accuracies - np.array([r["accuracy_ci_low"] * 100 for r in rows]),
                                           np.array([r["accuracy_ci_high"] * 100 for r in rows]) - accuracies],
                        fmt="none", ecolor="#253245", capsize=4)
    axes[0, 0].set(title="Label accuracy (95% Wilson interval)", ylabel="%", ylim=(0, 100))
    delta = np.array([r["delta_pp"] for r in rows])
    axes[0, 1].bar(x, delta, color=colors)
    # Percentile intervals need not contain the observed mean on tiny samples;
    # vertical segments avoid imposing nonnegative centered error bars.
    for i, row in enumerate(rows):
        axes[0, 1].vlines(i, row["delta_ci_low_pp"], row["delta_ci_high_pp"], color="#253245")
        axes[0, 1].hlines([row["delta_ci_low_pp"], row["delta_ci_high_pp"]], i-.08, i+.08, color="#253245")
    axes[0, 1].axhline(0, color="#697b90", linewidth=.8)
    axes[0, 1].set(title="Paired accuracy change (95% bootstrap)", ylabel="percentage points vs baseline")
    axes[0, 2].bar(x-.18, [r["gains"] for r in rows], width=.36, color="#398269", label="wrong → correct")
    axes[0, 2].bar(x+.18, [r["losses"] for r in rows], width=.36, color="#bd4a4a", label="correct → wrong")
    axes[0, 2].set(title="Paired correctness changes", ylabel="questions", ylim=(0, None))
    axes[0, 2].legend()
    for ax, field, title, ylabel in ((axes[1, 0], "total_ms", "One-sweep time: sum of batch medians", "ms"),
                                    (axes[1, 1], "speedup_vs_baseline", "Measured speed ratio", "baseline / method"),
                                    (axes[1, 2], "questions_per_second", "Scored-question throughput", "questions / s")):
        ax.bar(x, [r[field] for r in rows], color=colors)
        ax.set(title=title, ylabel=ylabel)
    axes[1, 1].axhline(1, color="#697b90", linestyle="--", linewidth=1)
    for ax in axes.flat:
        ax.set_xticks(x, names, rotation=25, ha="right")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    dataset = meta["dataset"]
    status = "PRETRAINED" if meta["pretrained"] else "RANDOM SMOKE: NOT A BENCHMARK RESULT"
    subset = " SUBSET" if summary["is_subset"] else " complete split"
    batch = summary["batching"]
    subtitle = (f"Zero-shot chat label accuracy; not lm-eval acc_norm; B/rank={batch['batch_size_per_rank']}, "
                f"{batch['num_batches']} batches, {batch['timing_repeats']} timing repeats/batch")
    if batch["recorded"]:
        subtitle += (f"\nReal tokens/rank-batch: {batch['real_tokens_per_rank_batch_min']}–"
                     f"{batch['real_tokens_per_rank_batch_max']} (mean {batch['real_tokens_per_rank_batch_mean']:.1f}); "
                     "padding excluded from MoE capacity")
    if not meta["pretrained"]:
        subtitle += "; smoke is only a workflow check"
    fig.suptitle(f"OpenBookQA {dataset['split']}{subset}: {dataset['num_examples']}/{dataset['full_split_size']} questions | EP{meta['world_size']} | {status}\n"
                 + subtitle, fontsize=13)
    for extension in ("png", "svg"):
        fig.savefig(directory / f"openbookqa_comparison.{extension}", dpi=150)
    plt.close(fig)


def phase_rows(data, summary):
    """Join separately instrumented stage measurements to the formal throughput."""
    if not any("phase_profile" in result for result in data["results"]):
        return []
    rows = []
    for result, comp in zip(data["results"], summary["comparisons"], strict=True):
        profile = result["phase_profile"]
        stages = profile["sweep_stage_ms"]
        wall = number(profile["sweep_wall_ms"], "diagnostic wall time", positive=True)
        row = {"method": result["method"], "gamma": result["gamma"],
               "formal_questions_per_second": comp["questions_per_second"],
               "formal_sweep_ms": comp["total_ms"], "phase_repeats": profile["repeats"],
               "diagnostic_wall_ms": wall}
        for stage in ("routing", "dispatch", "expert", "return_combine"):
            row[stage + "_ms"] = number(stages[stage], stage, minimum=0)
        row["other_ms"] = number(profile["sweep_other_ms"], "residual")
        _equal(sum(stages.values()) + row["other_ms"], wall, "Inconsistent diagnostic time breakdown")
        rows.append(row)
    return rows


def phase_html(data, summary):
    measurements = phase_rows(data, summary)
    if not measurements:
        return ""
    keys = ("formal_questions_per_second", "routing_ms", "dispatch_ms", "expert_ms",
            "return_combine_ms", "other_ms", "diagnostic_wall_ms")
    table_rows = []
    for row in measurements:
        cells = ''.join(f'<td>{row[key]:.2f}</td>' for key in keys)
        table_rows.append(f'<tr><th>{escape(_name(row))}</th>{cells}</tr>')
    pairs = []
    by_key = {(r["method"], r["gamma"]): r for r in measurements}
    predictions = {(r["method"], r["gamma"]): r["predictions"] for r in data["results"]}
    for packed in measurements:
        gamma = packed["gamma"]
        original = by_key.get(("ed_global", gamma))
        if packed["method"] == "ed_global_packed" and original is not None:
            speed = original["formal_sweep_ms"] / packed["formal_sweep_ms"]
            changed = sum(a["predicted_label"] != b["predicted_label"] for a, b in zip(
                predictions["ed_global", gamma], predictions["ed_global_packed", gamma], strict=True))
            pairs.append(f'<p>γ={gamma:g}：Packed / 原版 Global ED 正式吞吐比 <b>{speed:.3f}×</b>，'
                         f'首轮预测有 {changed} 题标签不同。预计算批次布局在计时区间外。</p>')
    return ('<h2>分阶段诊断</h2>' + ''.join(pairs) + '<p>吞吐来自无分阶段插桩的正式测量。各阶段来自另外的诊断 forward，'
            '沿同一关键 rank 汇总。dispatch 包括打包与发送，返回阶段包括回传与合并，'
            '其余是诊断 wall time 减去四段的余量。单位为一次数据集 sweep 的毫秒。</p>'
            '<table><thead><tr><th>配置</th><th>正式 题/s</th><th>路由</th><th>打包/分发</th>'
            '<th>专家</th><th>返回/合并</th><th>其余</th><th>诊断总耗时</th></tr></thead><tbody>'
            + ''.join(table_rows) + '</tbody></table>')


def render_html(data, summary, image_bytes):
    esc = lambda value: escape(str(value), quote=True)
    meta, dataset = summary["metadata"], summary["metadata"]["dataset"]
    status = "真实预训练权重" if meta["pretrained"] else "随机模型 SMOKE：仅验证流程，不能作为 OpenBookQA 真实成绩"
    subset = "子集检查" if summary["is_subset"] else "完整 split"
    batch = summary["batching"]
    workload = (f"每卡最多 <b>{batch['batch_size_per_rank']}</b> 道题，"
                f"共 <b>{batch['num_batches']}</b> 个同步 batch，每个 batch 计时 <b>{batch['timing_repeats']}</b> 次。")
    if batch["recorded"]:
        workload += (f"每个源 GPU 每批真实 tokens：<b>{batch['real_tokens_per_rank_batch_min']}–"
                     f"{batch['real_tokens_per_rank_batch_max']}</b>，均值 <b>{batch['real_tokens_per_rank_batch_mean']:.1f}</b>"
                     f"（含无题服务 rank）。全数据一轮共有 {batch['padding_tokens_total']} 个 padding 位置；"
                     "<b>padding 不参与 MoE 路由、专家计算和容量竞争</b>，attention 的填充开销仍计时。")
    else:
        workload += "旧格式未记录实际 token/padding 分布，不能据此宣称高负载或 padding 排除。"
    rows = []
    for row in summary["comparisons"]:
        rows.append(f'<tr><th>{esc(_name(row))}</th><td>{row["correct"]}/{row["num_questions"]}</td>'
                    f'<td>{row["accuracy"]*100:.2f}%<small>[{row["accuracy_ci_low"]*100:.2f}, {row["accuracy_ci_high"]*100:.2f}]</small></td>'
                    f'<td>{row["delta_pp"]:+.2f} pp<small>[{row["delta_ci_low_pp"]:+.2f}, {row["delta_ci_high_pp"]:+.2f}]</small></td>'
                    f'<td>{row["gains"]} / {row["losses"]}</td><td>{row["repeat_prediction_disagreements"]}</td><td>{row["total_ms"]:.1f}</td>'
                    f'<td>{row["speedup_vs_baseline"]:.3f}×</td><td>{row["questions_per_second"]:.2f}</td></tr>')
    baseline = next(result for result in data["results"] if result["method"] == "baseline")
    policies = data["results"]
    header = '<th>问题 / 标准答案</th>' + ''.join(f'<th>{esc(_name(r))}</th>' for r in policies)
    questions = []
    for i, question in enumerate(baseline["predictions"]):
        choice_text = '\n'.join(f"{c['label']}. {c['text']}" for c in question["choices"])
        cells = [f'<td><b>{esc(question["id"])}</b> · 正确答案 {esc(question["answer_key"])}'
                 f'<small>rank {question["rank"]} · group {question["group"]} · slot {question.get("batch_slot", 0)}</small>'
                 f'<details><summary>{esc(question["question"])}</summary><pre>{esc(choice_text)}</pre></details></td>']
        changed = False
        for policy in policies:
            answer = policy["predictions"][i]
            changed |= answer["predicted_label"] != question["predicted_label"]
            probabilities = ' · '.join(f'{label}: {p:.3f}' for label, p in zip(LABELS, answer["label_probs"], strict=True))
            cells.append(f'<td class="{"correct" if answer["correct"] else "wrong"}"><b>{esc(answer["predicted_label"])}</b> '
                         f'{"正确" if answer["correct"] else "错误"}<small>{esc(probabilities)}</small></td>')
        questions.append(f'<tr class="{"changed" if changed else "unchanged"}">{"".join(cells)}</tr>')
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenBookQA · Baseline / Expanded Drop</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5fa;color:#1c2d43;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1500px;margin:auto;padding:30px 24px}}h1{{font-size:30px}}h2{{font-size:21px}}small{{display:block;color:#5d6b7e;font-size:12px}}
.status{{padding:16px;border-radius:10px;background:{'#e2f0e7' if meta['pretrained'] else '#ffdfa5'}}}.note{{padding:16px;background:#e6edf7;border-left:4px solid #3864ab}}
.panel{{background:white;padding:20px;margin:22px 0;border-radius:12px;border:1px solid #d4deea}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #dce3eb}}thead{{background:#eef2f7}}.correct{{background:#f0f8f2}}.wrong{{background:#fff0ef}}
.changed td:first-child{{border-left:4px solid #c36423}}img{{width:100%;height:auto}}pre{{white-space:pre-wrap;font:14px/1.7 ui-monospace,Consolas,monospace}}summary{{cursor:pointer}}
.questions td:first-child{{min-width:340px}}.questions td{{min-width:160px}}code{{overflow-wrap:anywhere}}@media(max-width:700px){{main{{padding:18px 10px}}h1{{font-size:25px}}}}
</style></head><body><main><h1>OpenBookQA · Baseline / Expanded Drop 对比</h1>
<p class="status">{esc(status)} · EP{meta['world_size']} · {esc(dataset['split'])} · {esc(subset)} {dataset['num_examples']}/{dataset['full_split_size']} 题</p>
<p class="note">零样本、无 fact1/额外知识、Qwen 非 thinking 聊天模板；只读取问题与全部选项，对下一位置 A/B/C/D 的分数取最大值。Baseline 保留原始 top-k；Local ED 只扩展来源 GPU 的专家，Global ED 将所有 GPU 的全部专家列为候选。Budget ED 优先保留原始路由，只为缺额 token 提议最多 4 个全局候选，最终最多使用原始 k 个专家。容量按来源 GPU 的真实 token 数计算。此成绩是本项目的 label accuracy，不能直接当作 lm-eval 的 acc_norm 或论文表格复现值。</p>
<h2>评估负载与重复计时</h2><p class="note">{workload}</p>
<p>TD/ED 的容量由同一源 GPU 当前 batch 的真实 tokens 共同竞争。改变 batch 会改变路由选择，因此这里评估的是指定 batch 配置下的模型行为；不能假定它与逐题执行有相同准确率。所有方法使用同一批次分配和相同问题。</p>
<div class="panel scroll"><table><thead><tr><th>方法</th><th>正确数</th><th>准确率 / Wilson 95% CI</th><th>相对 baseline / 配对 95% CI</th><th>改善 / 退化题数</th><th>重复预测变化次数</th><th>总 forward ms</th><th>实测速率比</th><th>题/秒</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>准确率以不重复题目为分母，只使用第一次测量的预测，不对重复结果投票；重复计时或占位位置不增加样本数。“重复预测变化次数”统计后续各次测量中与该题第一次预测不同的标签数，同一题可累计多次，上限为题数 × (重复次数 − 1)，旧文件缺省为 0。准确率差使用固定预测的逐题配对 bootstrap（{BOOTSTRAP_RESAMPLES} 次，seed={BOOTSTRAP_SEED}）；它不是计时置信区间，也没有建模批内路由竞争产生的相关性。应在 validation 上选 γ，然后用 test 报告结果，避免按 test 最高分选参数。</p>
<div class="panel"><img alt="OpenBookQA 准确率、配对变化、耗时和吞吐对比" src="data:image/png;base64,{encoded}"></div>
<p>每次测量先取最慢 rank 的耗时，再对每个 batch 的 {batch['timing_repeats']} 次测量取中位数，最后将各 batch 中位数相加，得到完成一轮 {dataset['num_examples']} 题的耗时估计。总时间不是重复测量耗时的总和。包含专家通信和空 rank 的服务时间，排除加载、分词、预热、报告写入。图中速度比没有误差条，同一作业内重复不等于多次独立作业验证。{esc(meta.get('timing_note', ''))}</p>
{phase_html(data, summary)}
<h2>逐题预测</h2><p>左侧橙线标记至少一种方法改变了预测。概率仅在 A/B/C/D 四个标签内归一化，不是校准后的答对概率。</p>
<div class="panel scroll"><table class="questions"><thead><tr>{header}</tr></thead><tbody>{''.join(questions)}</tbody></table></div>
<p>数据 revision：<code>{esc(dataset['revision'])}</code><br>数据 SHA-256：<code>{esc(dataset['sha256'])}</code></p>
<small>导出：openbookqa_comparison.png / .svg / .csv，openbookqa_summary.json，openbookqa_predictions.csv。exact McNemar p 值仅作为描述性配对检验保存于汇总，没有做多重比较校正。</small>
</main></body></html>'''


def generate_report(input_path, output_dir):
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    summary = summarize(data)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    draw(summary, directory)
    phases = phase_rows(data, summary)
    if phases:
        with (directory / "openbookqa_phases.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(phases[0]))
            writer.writeheader()
            writer.writerows(phases)
    with (directory / "openbookqa_comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(summary["comparisons"])
    with (directory / "openbookqa_predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["method", "gamma", "id", "index", "rank", "group", "batch_slot", "prompt_tokens",
                  "answer_key", "predicted_label", "correct"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in data["results"]:
            for prediction in result["predictions"]:
                writer.writerow({"method": result["method"], "gamma": result["gamma"],
                                 **{f: prediction.get(f, 0 if f == "batch_slot" else None) for f in fields[2:]}})
    (directory / "openbookqa_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    html = render_html(data, summary, (directory / "openbookqa_comparison.png").read_bytes())
    (directory / "index.html").write_text(html, encoding="utf-8")
    return directory / "index.html"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/openbookqa_report"))
    args = parser.parse_args(argv)
    print(generate_report(args.input, args.output).resolve())


if __name__ == "__main__":
    main()
