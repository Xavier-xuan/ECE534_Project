"""Recompute scores and uncertainty from paired question-level observations."""
import copy
import json
import math
import statistics

import pytest

from capacity_qwen import openbookqa_report as report


def fixture_data():
    def prediction(index, selected):
        logits = [2.0 if label == selected else 0.0 for label in report.LABELS]
        weights = [math.exp(v) for v in logits]
        return {"id": f"q{index}", "index": index, "rank": index % 4, "group": index // 4,
                "question": "Which answer is correct?", "choices": [{"label": label, "text": "Choice " + label} for label in report.LABELS],
                "answer_key": "A", "predicted_label": selected, "correct": selected == "A",
                "label_logits": logits, "label_probs": [v / sum(weights) for v in weights]}

    def result(method, labels, factor):
        return {"method": method, "gamma": None if method == "baseline" else 1.0,
                "predictions": [prediction(i, label) for i, label in enumerate(labels)],
                "timing": {"critical_batch_ms": [40.0 * factor, 30.0 * factor],
                           "per_rank_batch_ms": [[20.0 * factor, 10.0 * factor], [30.0 * factor, 20.0 * factor],
                                                 [40.0 * factor, 30.0 * factor], [25.0 * factor, 25.0 * factor]],
                           "num_questions": 5}, "peak_memory_allocated_gib": 20.0}
    return {"schema_version": 1,
            "metadata": {"experiment": "expert_parallel_openbookqa", "pretrained": True, "world_size": 4,
                         "protocol": "zero_shot_chat_label_logprob_v1", "normalization": "qwen", "model": "fixture_model",
                         "dataset": {"name": "OpenBookQA", "split": "test", "revision": "fixture_revision",
                                     "sha256": "fixture_sha256", "num_examples": 5, "full_split_size": 500},
                         "timing_note": "Fixture timings only"},
            "results": [result("baseline", ["A", "B", "A", "C", "D"], 1.0),
                        result("ed", ["B", "A", "A", "D", "A"], .5)]}


def test_paired_scores_counts_speed_and_partial_batch_denominator():
    summary = report.summarize(fixture_data())
    baseline, ed = summary["comparisons"]
    assert summary["is_subset"] is True
    assert baseline["correct"] == 2
    assert baseline["accuracy"] == .4
    assert ed["correct"] == 3
    assert ed["accuracy"] == .6
    assert ed["delta_pp"] == 20
    assert (ed["gains"], ed["losses"], ed["both_correct"], ed["both_wrong"]) == (2, 1, 1, 1)
    assert ed["prediction_changes"] == 4
    assert ed["total_ms"] == 35
    assert ed["speedup_vs_baseline"] == 2
    assert ed["questions_per_second"] == pytest.approx(5000 / 35)
    assert baseline["delta_ci_low_pp"] == baseline["delta_ci_high_pp"] == 0


def test_wilson_bounds_and_exact_mcnemar_known_cases():
    low, high = report.wilson_interval(0, 10)
    assert low == pytest.approx(0, abs=1e-15)
    assert high == pytest.approx(.2775327998628892)
    low, high = report.wilson_interval(10, 10)
    assert low == pytest.approx(.7224672001371107)
    assert high == pytest.approx(1)
    assert report.exact_mcnemar(0, 0) == 1
    assert report.exact_mcnemar(6, 0) == .03125
    assert report.exact_mcnemar(2, 1) == 1
    assert report.exact_mcnemar(2, 5) == report.exact_mcnemar(5, 2)


def test_bootstrap_is_paired_deterministic_and_handles_boundary():
    assert report.paired_interval([1, 1, 1]) == (100.0, 100.0)
    assert report.paired_interval([0, 0, 0]) == (0.0, 0.0)
    assert report.paired_interval([-1, 0, 1, 1, 0]) == report.paired_interval([-1, 0, 1, 1, 0])
    low, high = report.paired_interval([-1, 0, 1, 1, 0])
    assert -100 <= low <= high <= 100


@pytest.mark.parametrize("change, match", [
    (lambda d: d["results"][1]["predictions"][0].update(correct=True), "correct disagrees"),
    (lambda d: d["results"][1]["predictions"][0].update(label_probs=[.25] * 4), "softmax"),
    (lambda d: d["results"][1]["predictions"][0].update(label_logits=[float("nan"), 0, 0, 0]), "NaN"),
    (lambda d: d["results"][1]["predictions"][0].update(question="Changed input"), "identical ordered"),
    (lambda d: d["results"][1]["predictions"].pop(), "exactly num_examples"),
    (lambda d: d["results"][1]["timing"]["critical_batch_ms"].__setitem__(0, 1), "slowest rank"),
    (lambda d: d["results"][1]["timing"]["per_rank_batch_ms"].pop(), "every rank"),
    (lambda d: d["results"].append(copy.deepcopy(d["results"][1])), "Duplicate method"),
    (lambda d: d["results"][0].update(gamma=1), "Baseline gamma"),
    (lambda d: d["results"][1]["predictions"][1].update(id="q0"), "Duplicate question"),
    (lambda d: d["results"][1]["predictions"][1].update(rank=0), "Duplicate question"),
])
def test_invalid_or_unpaired_results_are_rejected(change, match):
    data = fixture_data()
    change(data)
    with pytest.raises(ValueError, match=match):
        report.summarize(data)


def test_argmax_and_prompt_token_identity_are_enforced():
    data = fixture_data()
    row = data["results"][1]["predictions"][0]
    row.update(predicted_label="C", correct=False)
    with pytest.raises(ValueError, match="argmax"):
        report.summarize(data)
    data = fixture_data()
    data["results"][1]["predictions"][0]["prompt_token_sha256"] = "changed"
    with pytest.raises(ValueError, match="token hashes"):
        report.summarize(data)


def test_optional_td_and_multiple_gammas_preserve_unique_pairs():
    data = fixture_data()
    td = copy.deepcopy(data["results"][1])
    td["method"] = "td"
    ed = copy.deepcopy(data["results"][1])
    ed["gamma"] = 2.0
    data["results"].extend([td, ed])
    summary = report.summarize(data)
    assert [(r["method"], r["gamma"]) for r in summary["comparisons"]] == [("baseline", None), ("ed", 1), ("td", 1), ("ed", 2)]
    assert all(row["num_questions"] == 5 for row in summary["comparisons"])


def test_incomplete_checkpoint_cannot_be_presented_as_final_comparison():
    data = fixture_data()
    data["metadata"]["completed"] = False
    with pytest.raises(ValueError, match="incomplete"):
        report.summarize(data)
    data["metadata"]["completed"] = True
    assert len(report.summarize(data)["comparisons"]) == 2


def test_html_escapes_question_choices_and_metadata_marks_smoke():
    data = fixture_data()
    data["metadata"]["pretrained"] = False
    data["metadata"]["timing_note"] = "<script>alert(1)</script>"
    for result in data["results"]:
        result["predictions"][0]["question"] = '<img src=x onerror="alert(1)">'
        result["predictions"][0]["choices"][0]["text"] = "<script>bad()</script>"
    summary = report.summarize(data)
    html = report.render_html(data, summary, b"fixture png")
    assert "<script>" not in html
    assert '<img src=x' not in html
    assert "&lt;script&gt;" in html
    assert "SMOKE" in html and "子集检查" in html
    assert "data:image/png;base64," in html
    assert "不能直接当作 lm-eval" in html


def test_export_complete_artifacts(tmp_path):
    data = fixture_data()
    source = tmp_path / "data.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    directory = tmp_path / "report"
    html = report.generate_report(source, directory)
    assert html.name == "index.html"
    expected = {"index.html", "openbookqa_comparison.png", "openbookqa_comparison.svg",
                "openbookqa_comparison.csv", "openbookqa_summary.json", "openbookqa_predictions.csv"}
    assert {p.name for p in directory.iterdir()} == expected
    assert all(p.stat().st_size > 50 for p in directory.iterdir())
    summary = json.loads((directory / "openbookqa_summary.json").read_text(encoding="utf-8"))
    assert summary["comparisons"][1]["delta_pp"] == 20
    assert len((directory / "openbookqa_predictions.csv").read_text(encoding="utf-8-sig").splitlines()) == 11


def batched_fixture():
    """Nine unique questions, B=2/rank, and a tail with three service-only ranks."""
    data = fixture_data()
    meta = data["metadata"]
    meta.update(batch_size_per_rank=2, timing_repeats=3, moe_padding_excluded=True)
    meta["dataset"]["num_examples"] = 9
    raw = [[[100., 1., 1.], [11., 3., 1.]],
           [[1., 100., 1.], [1., 12., 2.]],
           [[1., 1., 100.], [2., 2., 13.]],
           [[1., 1., 1.], [4., 4., 4.]]]
    for result in data["results"]:
        template = result["predictions"][0]
        predictions = []
        for index in range(9):
            row = copy.deepcopy(template)
            row.update(id=f"q{index}", index=index, rank=index % 4, group=index // 8,
                       batch_slot=(index % 8) // 4, prompt_tokens=3 + index, prompt_token_sha256=f"hash-{index}")
            predictions.append(row)
        result["predictions"] = predictions
        factor = 1 if result["method"] == "baseline" else .5
        samples = [[[value * factor for value in batch] for batch in rank] for rank in raw]
        critical = [[max(samples[rank][group][repeat] for rank in range(4)) for repeat in range(3)] for group in range(2)]
        result["timing"] = {"num_questions": 9, "num_batches": 2, "per_rank_repeat_ms": samples,
                            "critical_repeat_ms": critical,
                            "per_rank_batch_ms": [[statistics.median(batch) for batch in rank] for rank in samples],
                            "critical_batch_ms": [statistics.median(batch) for batch in critical]}
    meta["batch_workloads"] = []
    for group in range(2):
        ranks = []
        for rank in range(4):
            indices = [group * 8 + slot * 4 + rank for slot in range(2) if group * 8 + slot * 4 + rank < 9]
            lengths = [3 + i for i in indices]
            sequence, batch_rows = max(lengths, default=1), max(1, len(indices))
            slots, real = sequence * batch_rows, sum(lengths)
            ranks.append({"rank": rank, "indices": indices, "real_questions": len(indices), "real_tokens": real,
                          "input_slots": slots, "padded_tokens": slots - real, "sequence_length": sequence,
                          "batch_rows": batch_rows, "service_only": not indices})
        meta["batch_workloads"].append({"group": group, "ranks": ranks})
    return data


def test_batched_tail_and_median_of_rank_maxima_without_inflating_question_count():
    data = batched_fixture()
    summary = report.summarize(data)
    baseline, ed = summary["comparisons"]
    assert baseline["num_questions"] == 9
    assert baseline["num_batches"] == 2
    assert baseline["total_ms"] == 112
    # max(median(rank)) would incorrectly report 1 + 4 = 5 ms.
    assert baseline["total_ms"] != sum(max(r[g] for r in data["results"][0]["timing"]["per_rank_batch_ms"]) for g in range(2))
    assert ed["total_ms"] == 56
    assert ed["speedup_vs_baseline"] == 2
    assert ed["questions_per_second"] == pytest.approx(9000 / 56)
    assert summary["batching"]["real_tokens_per_rank_batch_min"] == 0
    assert summary["batching"]["real_tokens_per_rank_batch_max"] == 16
    assert summary["batching"]["real_tokens_per_rank_batch_mean"] == 63 / 8
    assert summary["batching"]["padding_tokens_total"] == 19
    assert summary["batching"]["moe_padding_excluded"] is True
    assert sum(p["prompt_tokens"] for p in data["results"][0]["predictions"]) == 63


@pytest.mark.parametrize("change, match", [
    (lambda d: d["results"][1]["predictions"][4].update(batch_slot=0), "Duplicate question"),
    (lambda d: d["results"][1]["predictions"][0].pop("batch_slot"), "batch_slot"),
    (lambda d: d["results"][1]["predictions"][0].update(prompt_token_sha256=""), "token hashes"),
    (lambda d: d["results"][1]["predictions"][0].update(prompt_token_sha256="different"), "token hashes"),
    (lambda d: d["results"][1]["timing"]["critical_batch_ms"].__setitem__(0, 1), "median of per-repeat"),
    (lambda d: d["results"][1]["timing"]["critical_repeat_ms"][0].__setitem__(0, 1), "slowest rank in that repeat"),
    (lambda d: d["results"][1]["timing"]["per_rank_repeat_ms"][0][0].pop(), "every rank, group and repeat"),
    (lambda d: d["results"][1]["timing"].pop("critical_repeat_ms"), "every group and repeat"),
    (lambda d: d["results"][1]["timing"]["per_rank_batch_ms"][0].__setitem__(0, 100), "Per-rank batch timing"),
    (lambda d: d["metadata"]["batch_workloads"][0]["ranks"][0].update(real_tokens=14, padded_tokens=0), "unpadded prompt"),
    (lambda d: d["metadata"]["batch_workloads"][0]["ranks"][0].update(padded_tokens=0), "padding must equal"),
    (lambda d: d["metadata"]["batch_workloads"][1]["ranks"][1].update(real_questions=1), "question count"),
    (lambda d: d["metadata"]["batch_workloads"][1]["ranks"][1].update(service_only=False), "service_only"),
    (lambda d: d["metadata"].update(moe_padding_excluded=False), "exclude padding"),
    (lambda d: d["metadata"].pop("batch_workloads"), "requires batch_workloads"),
])
def test_batched_corruption_is_rejected(change, match):
    data = batched_fixture()
    change(data)
    with pytest.raises(ValueError, match=match):
        report.summarize(data)


def test_batched_html_identifies_actual_workload_and_repetition_semantics():
    data = batched_fixture()
    summary = report.summarize(data)
    html = report.render_html(data, summary, b"fixture png")
    assert "每卡最多 <b>2</b> 道题" in html
    assert "共 <b>2</b> 个同步 batch" in html
    assert "计时 <b>3</b> 次" in html
    assert "padding 不参与 MoE" in html
    assert "总时间不是重复测量耗时的总和" in html
    assert "改变 batch 会改变路由选择" in html
    assert "第一次测量的预测" in html


def test_legacy_data_keeps_original_scores_without_claiming_recorded_padding_policy():
    summary = report.summarize(fixture_data())
    assert summary["batching"]["batch_size_per_rank"] == 1
    assert summary["batching"]["timing_repeats"] == 1
    assert summary["batching"]["recorded"] is False
    assert summary["comparisons"][1]["total_ms"] == 35
    assert summary["comparisons"][1]["padding_tokens_total"] is None


def test_repeat_prediction_changes_are_reported_without_voting_or_recounting_accuracy():
    data = batched_fixture()
    original = report.summarize(data)
    data["results"][1]["repeat_prediction_disagreements"] = 7
    summary = report.summarize(data)
    assert summary["comparisons"][1]["repeat_prediction_disagreements"] == 7
    assert summary["comparisons"][1]["correct"] == original["comparisons"][1]["correct"]
    assert summary["comparisons"][1]["accuracy"] == original["comparisons"][1]["accuracy"]
    assert report.summarize(fixture_data())["comparisons"][0]["repeat_prediction_disagreements"] == 0
    assert "repeat_prediction_disagreements" in report.CSV_FIELDS
    html = report.render_html(data, summary, b"fixture png")
    assert "重复预测变化次数" in html and "不对重复结果投票" in html


@pytest.mark.parametrize("invalid", [-1, True, 1.5, 19])
def test_repeat_prediction_changes_cannot_exceed_later_prediction_count(invalid):
    data = batched_fixture()  # N=9, R=3, at most 18 changed later predictions.
    data["results"][1]["repeat_prediction_disagreements"] = invalid
    with pytest.raises(ValueError, match="repeat_prediction_disagreements"):
        report.summarize(data)
