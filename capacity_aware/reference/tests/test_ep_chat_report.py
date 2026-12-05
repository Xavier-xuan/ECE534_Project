import json

import pytest

from capacity_qwen.ep_chat_report import generate_report, render_html, summarize


def example():
    data = {"schema_version": 1, "metadata": {"experiment": "expert_parallel_chat", "pretrained": False,
            "world_size": 2, "model": "tiny smoke", "ed_mode": "prefill", "gamma": 1.0,
            "normalization": "qwen", "decoding": "greedy", "max_new_tokens": 3,
            "timing_note": "Each rank serves until every rank finishes."}, "runs": []}
    for repeat in range(2):
        for method in ("baseline", "ed"):
            factor = 1 if method == "baseline" else .5
            prompts = []
            for rank in range(2):
                count = 3 if rank == 0 else 1
                prompts.append({"id": f"question-{rank}", "rank": rank,
                                "messages": [{"role": "user", "content": "Compute 6 * 7."}],
                                "prompt_tokens": 32, "answer": "42", "generated_token_ids": [3] * count,
                                "generated_tokens": count, "finish_reason": "length" if rank == 0 else "eos",
                                "prefill_ms": 10 * factor, "decode_ms_samples": [5 * factor] * (count - 1),
                                "answer_completion_ms": (20 if rank == 0 else 10) * factor,
                                "e2e_ms": 22 * factor, "peak_memory_allocated_gib": 1.5})
            data["runs"].append({"method": method, "repeat": repeat, "group": 0, "prompts": prompts,
                                 "critical_prefill_ms": 10 * factor, "critical_e2e_ms": 22 * factor,
                                 "global_generated_tokens": 4, "throughput_tokens_per_s": 4000 / (22 * factor)})
    return data


def test_pair_ratios_and_active_decode():
    summary, rows, pairs = summarize(example())
    assert summary["pair_count"] == 2
    assert summary["median_paired_prefill_speedup"] == 2
    assert summary["median_paired_e2e_speedup"] == 2
    assert summary["median_paired_throughput_ratio"] == 2
    assert summary["quality_score"] is None
    assert len(rows) == 8
    assert rows[0]["mean_active_decode_ms"] == 5
    assert rows[1]["mean_active_decode_ms"] is None
    assert rows[1]["answer_completion_ms"] < rows[1]["e2e_ms"]
    assert len(pairs) == 2


@pytest.mark.parametrize("mutation, message", [
    (lambda d: d["metadata"].update(experiment="expert_parallel_prefill"), "schema"),
    (lambda d: d["runs"][0].update(critical_e2e_ms=23), "critical_e2e"),
    (lambda d: d["runs"][0].update(throughput_tokens_per_s=1), "throughput"),
    (lambda d: d["runs"][0]["prompts"][0].update(generated_tokens=2), "generated_tokens"),
    (lambda d: d["runs"][0]["prompts"][0].update(decode_ms_samples=[5]), "decode_ms_samples"),
    (lambda d: d["runs"][0]["prompts"][0].update(answer_completion_ms=30), "answer_completion"),
    (lambda d: d["runs"].pop(), "baseline and ED"),
    (lambda d: d["runs"][1]["prompts"][0].update(prompt_tokens=99), "identical prompts"),
    (lambda d: d["runs"][0]["prompts"].pop(), "every rank"),
    (lambda d: d["runs"][1]["prompts"][0].update(prompt_token_sha256="different"), "token hashes"),
    (lambda d: d["metadata"].update(extra=float("nan")), "NaN or infinity"),
])
def test_reject_inconsistent_results(mutation, message):
    data = example()
    mutation(data)
    with pytest.raises(ValueError, match=message):
        summarize(data)


def test_html_escapes_inputs_and_marks_smoke():
    data = example()
    payload = '<script>alert("x")</script><img src=x onerror=alert(1)>'
    data["metadata"]["model"] = payload
    for run in data["runs"]:
        run["prompts"][0]["answer"] = payload
        run["prompts"][0]["messages"][0]["content"] = payload
    summary, _, pairs = summarize(data)
    html = render_html(summary, pairs, b"test png")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;img" in html
    assert "随机模型 SMOKE" in html
    assert "不自动打分" in html
    assert html.count('<section class="case">') == 2
    assert "data:image/png;base64," in html


def test_exports_are_self_contained_and_complete(tmp_path):
    source = tmp_path / "chat.json"
    source.write_text(json.dumps(example()), encoding="utf-8")
    destination = tmp_path / "report"
    page = generate_report(source, destination)
    assert page == destination / "index.html"
    assert {p.name for p in destination.iterdir()} == {
        "index.html", "chat_comparison.png", "chat_comparison.svg", "chat_comparison.csv", "chat_summary.json"}
    assert (destination / "chat_comparison.png").read_bytes().startswith(b"\x89PNG")
    assert len((destination / "chat_comparison.csv").read_text(encoding="utf-8-sig").splitlines()) == 9
    assert json.loads((destination / "chat_summary.json").read_text(encoding="utf-8"))["pair_count"] == 2


def test_ratios_use_matching_repeats_not_ratio_of_global_medians():
    data = example()
    # Only change repeat 1 ED's times; paired speed ratios become 2 and 0.5.
    run = data["runs"][3]
    for prompt in run["prompts"]:
        for field in ("prefill_ms", "answer_completion_ms", "e2e_ms"):
            prompt[field] *= 4
        prompt["decode_ms_samples"] = [sample * 4 for sample in prompt["decode_ms_samples"]]
    run["critical_prefill_ms"] *= 4
    run["critical_e2e_ms"] *= 4
    run["throughput_tokens_per_s"] /= 4
    summary, _, _ = summarize(data)
    assert summary["median_paired_e2e_speedup"] == 1.25
