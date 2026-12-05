"""Offline baseline/Expanded Drop chat comparison: HTML, PNG/SVG and CSV.

Only consumes ep_chat schema v1. No model download or GPU is required.
Answers are displayed for human review, never converted into accuracy scores.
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


METHODS = ("baseline", "ed")
COLORS = {"baseline": "#3864ab", "ed": "#c36423"}
CSV_FIELDS = ["pretrained", "world_size", "ed_mode", "gamma", "repeat", "group", "method",
              "id", "rank", "prompt_tokens", "generated_tokens", "finish_reason", "prefill_ms",
              "active_decode_steps", "mean_active_decode_ms", "answer_completion_ms", "e2e_ms", "peak_memory_allocated_gib",
              "critical_prefill_ms", "critical_e2e_ms", "global_generated_tokens", "throughput_tokens_per_s"]


def _number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{label} must be {'positive' if positive else 'nonnegative'}")
    return float(value)


def _integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _equal(value, expected, label):
    _number(value, label)
    if not math.isclose(value, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"{label} differs from recomputed value: {value} != {expected}")


def _finite_tree(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Input contains NaN or infinity")
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _finite_tree(item)


def summarize(data):
    """Validate paired observations and recompute aggregate metrics."""
    _finite_tree(data)
    meta = data.get("metadata", {})
    if data.get("schema_version") != 1 or meta.get("experiment") != "expert_parallel_chat":
        raise ValueError("Expected ep_chat expert_parallel_chat schema v1")
    if not isinstance(meta.get("pretrained"), bool):
        raise ValueError("metadata.pretrained must distinguish pretrained from random smoke")
    world = _integer(meta.get("world_size"), "world_size", 1)
    if meta.get("ed_mode") not in ("prefill", "recompute"):
        raise ValueError("Unsupported ed_mode")
    if meta.get("normalization") != "qwen" or meta.get("decoding") != "greedy":
        raise ValueError("Chat comparison requires qwen normalization and greedy decoding")
    _number(meta.get("gamma"), "gamma")
    maximum = _integer(meta.get("max_new_tokens"), "max_new_tokens", 1)
    if not isinstance(meta.get("model"), str) or not isinstance(meta.get("timing_note", ""), str):
        raise ValueError("model and timing_note must be text")
    indexed = {}
    rows = []
    for run in data.get("runs", []):
        method = run["method"]
        if method not in METHODS:
            raise ValueError(f"Unsupported method: {method}")
        repeat = _integer(run["repeat"], "repeat")
        group = _integer(run["group"], "group")
        key = (repeat, group, method)
        if key in indexed:
            raise ValueError(f"Duplicate run {key}")
        prompts = run["prompts"]
        if len(prompts) != world:
            raise ValueError("A run must contain exactly one prompt for every rank")
        prompt_keys, ranks = set(), set()
        for prompt in prompts:
            rank = _integer(prompt["rank"], "rank")
            if rank >= world or rank in ranks:
                raise ValueError("Each active rank must have one prompt per group")
            ranks.add(rank)
            if not isinstance(prompt["id"], str) or not prompt["id"]:
                raise ValueError("Prompt id must be nonempty text")
            pkey = (prompt["id"], rank)
            if pkey in prompt_keys:
                raise ValueError("Duplicate prompt/rank pair")
            prompt_keys.add(pkey)
            messages = prompt["messages"]
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a nonempty list")
            for message in messages:
                if message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
                    raise ValueError("Expected textual system/user/assistant messages")
            if not isinstance(prompt["answer"], str):
                raise ValueError("answer must be text")
            _integer(prompt["prompt_tokens"], "prompt_tokens", 1)
            count = _integer(prompt["generated_tokens"], "generated_tokens", 1)
            if count > maximum or count != len(prompt["generated_token_ids"]):
                raise ValueError("generated_tokens differs from token IDs or exceeds max_new_tokens")
            for token in prompt["generated_token_ids"]:
                _integer(token, "generated token ID")
            if prompt["finish_reason"] not in ("eos", "length"):
                raise ValueError("finish_reason must be eos or length")
            if prompt["finish_reason"] == "length" and count != maximum:
                raise ValueError("length termination must reach max_new_tokens")
            prefill = _number(prompt["prefill_ms"], "prefill_ms", positive=True)
            elapsed = _number(prompt["e2e_ms"], "e2e_ms", positive=True)
            completion = _number(prompt["answer_completion_ms"], "answer_completion_ms", positive=True)
            if elapsed + 1e-8 < prefill:
                raise ValueError("e2e_ms cannot be shorter than prefill_ms")
            if completion + 1e-8 < prefill or completion > elapsed + 1e-8:
                raise ValueError("answer_completion_ms must fall between prefill_ms and e2e_ms")
            _number(prompt["peak_memory_allocated_gib"], "peak_memory_allocated_gib")
            decode = prompt["decode_ms_samples"]
            if not isinstance(decode, list) or len(decode) != count - 1:
                raise ValueError("decode_ms_samples must contain one active step per token after the first")
            for sample in decode:
                _number(sample, "active decode sample", positive=True)
            rows.append({"pretrained": meta["pretrained"], "world_size": world,
                         "ed_mode": meta["ed_mode"], "gamma": meta["gamma"],
                         "repeat": repeat, "group": group, "method": method,
                         **{field: prompt[field] for field in ("id", "rank", "prompt_tokens", "generated_tokens",
                             "finish_reason", "prefill_ms", "answer_completion_ms", "e2e_ms", "peak_memory_allocated_gib")},
                         "active_decode_steps": len(decode),
                         "mean_active_decode_ms": statistics.mean(decode) if decode else None,
                         **{field: run[field] for field in ("critical_prefill_ms", "critical_e2e_ms",
                             "global_generated_tokens", "throughput_tokens_per_s")}})
        _equal(run["critical_prefill_ms"], max(p["prefill_ms"] for p in prompts), "critical_prefill_ms")
        _equal(run["critical_e2e_ms"], max(p["e2e_ms"] for p in prompts), "critical_e2e_ms")
        _integer(run["global_generated_tokens"], "global_generated_tokens", 1)
        _equal(run["global_generated_tokens"], sum(p["generated_tokens"] for p in prompts), "global_generated_tokens")
        _equal(run["throughput_tokens_per_s"], run["global_generated_tokens"] * 1000 / run["critical_e2e_ms"],
               "throughput_tokens_per_s")
        indexed[key] = run
    if not indexed:
        raise ValueError("No chat runs found")
    pair_keys = sorted({key[:2] for key in indexed})
    paired = []
    for repeat, group in pair_keys:
        if any((repeat, group, method) not in indexed for method in METHODS):
            raise ValueError("Every repeat/group requires baseline and ED")
        baseline, ed = (indexed[(repeat, group, method)] for method in METHODS)
        bp = {(p["id"], p["rank"]): p for p in baseline["prompts"]}
        ep = {(p["id"], p["rank"]): p for p in ed["prompts"]}
        if set(bp) != set(ep):
            raise ValueError("Baseline and ED prompt IDs/ranks do not match")
        for pkey in bp:
            if bp[pkey]["messages"] != ep[pkey]["messages"] or bp[pkey]["prompt_tokens"] != ep[pkey]["prompt_tokens"]:
                raise ValueError("Paired baseline and ED must use identical prompts")
            if bp[pkey].get("prompt_token_sha256") != ep[pkey].get("prompt_token_sha256"):
                raise ValueError("Paired baseline and ED prompt token hashes differ")
        paired.append({"repeat": repeat, "group": group, "baseline": baseline, "ed": ed,
                       "prefill_speedup": baseline["critical_prefill_ms"] / ed["critical_prefill_ms"],
                       "e2e_speedup": baseline["critical_e2e_ms"] / ed["critical_e2e_ms"],
                       "throughput_ratio": ed["throughput_tokens_per_s"] / baseline["throughput_tokens_per_s"]})
    summary = {"schema_version": 1, "metadata": meta, "pair_count": len(paired),
               "median_paired_prefill_speedup": statistics.median(p["prefill_speedup"] for p in paired),
               "median_paired_e2e_speedup": statistics.median(p["e2e_speedup"] for p in paired),
               "median_paired_throughput_ratio": statistics.median(p["throughput_ratio"] for p in paired),
               "quality_score": None,
               "interpretation": "Paired timing ratios; generated lengths may differ. Answers require human or independent task evaluation. No accuracy score is inferred from matching the baseline.",
               "pairs": [{key: value for key, value in pair.items() if key not in METHODS} for pair in paired]}
    return summary, rows, paired


def _decode_mean(run):
    samples = [value for prompt in run["prompts"] for value in prompt["decode_ms_samples"]]
    return statistics.mean(samples) if samples else None


def draw(paired, meta, directory):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": .25})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    specs = [("Critical prefill / first-token forward", "ms", lambda r: r["critical_prefill_ms"]),
             ("Critical batch completion time", "ms", lambda r: r["critical_e2e_ms"]),
             ("Useful generated tokens / completion time", "tokens / s", lambda r: r["throughput_tokens_per_s"]),
             ("Useful generated tokens (including EOS)", "tokens", lambda r: r["global_generated_tokens"]),
             ("Mean active decode / recompute step", "ms", _decode_mean),
             ("Peak allocated GPU memory (maximum rank)", "GiB", lambda r: max(p["peak_memory_allocated_gib"] for p in r["prompts"]))]
    for ax, (title, ylabel, getter) in zip(axes.flat, specs, strict=True):
        for method in METHODS:
            values = [getter(pair[method]) for pair in paired]
            valid = [(i, value) for i, value in enumerate(values) if value is not None]
            if valid:
                ax.plot([i for i, _ in valid], [v for _, v in valid], marker="o", label=method.upper(), color=COLORS[method])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Paired batch: group / repeat")
        ax.set_ylim(bottom=0)
        if len(paired) <= 16:
            ax.set_xticks(range(len(paired)), [f"g{p['group']}/r{p['repeat']}" for p in paired], rotation=35)
        ax.grid(axis="y")
        if ax.lines:
            ax.legend()
        else:
            ax.text(.5, .5, "No active decode steps", ha="center", va="center", transform=ax.transAxes)
    status = "PRETRAINED" if meta["pretrained"] else "RANDOM SMOKE: NOT A QUALITY RESULT"
    fig.suptitle(f"EP{meta['world_size']} chat | {status} | ED mode={meta['ed_mode']} | gamma={meta['gamma']}\n"
                 "Same EP baseline; greedy generation; different answer lengths affect end-to-end ratios", fontsize=14)
    for extension in ("png", "svg"):
        fig.savefig(directory / f"chat_comparison.{extension}", dpi=150)
    plt.close(fig)


def render_html(summary, paired, image_bytes):
    meta = summary["metadata"]
    esc = lambda value: escape(str(value), quote=True)
    status = "真实预训练模型" if meta["pretrained"] else "随机模型 SMOKE：仅验证流程，不能评价回答质量"
    policy = ("ED 仅作用于 prompt 的 prefill；随后双方使用无容量限制的 baseline 路由和 KV cache。ED 的上下文扰动会保留在 KV cache 中。"
              if meta["ed_mode"] == "prefill" else
              "ED 在每一步重新计算当前完整前缀；双方均不使用 KV cache。随着前缀增长，ED 的容量竞争会改变先前词元的隐状态。此模式是完整前缀重算实验，不代表生产环境的缓存 decode 性能。")
    cards = "".join(f'<div class="card"><small>{label}</small><strong>{summary[key]:.3f}×</strong></div>'
                    for key, label in (("median_paired_prefill_speedup", "配对 prefill 耗时比 · baseline / ED"),
                                       ("median_paired_e2e_speedup", "配对完成耗时比 · baseline / ED"),
                                       ("median_paired_throughput_ratio", "配对吞吐比 · ED / baseline")))
    batches = []
    # Repeat zero provides the answer examples; all repetitions remain in plots and CSV.
    for pair in paired:
        if pair["repeat"] != 0:
            continue
        ed_by_key = {(p["id"], p["rank"]): p for p in pair["ed"]["prompts"]}
        for prompt in pair["baseline"]["prompts"]:
            other = ed_by_key[(prompt["id"], prompt["rank"])]
            messages = "".join(f'<div class="message"><b>{esc(m["role"])}</b><pre>{esc(m["content"])}</pre></div>' for m in prompt["messages"])
            answers = []
            for name, value in (("Baseline · 全局 top-k，无 expand/drop", prompt), ("Expanded Drop", other)):
                active_decode = statistics.mean(value["decode_ms_samples"]) if value["decode_ms_samples"] else None
                decode_text = f"{active_decode:.2f} ms" if active_decode is not None else "无 decode 步骤"
                answers.append(f'<div class="answer"><h3>{esc(name)}</h3><p class="metrics">'
                               f'{value["generated_tokens"]} tokens · 停止：{esc(value["finish_reason"])} · '
                               f'prefill {value["prefill_ms"]:.2f} ms · 活跃 decode 均值 {decode_text} · '
                               f'回答完成 {value["answer_completion_ms"]:.2f} ms · '
                               f'本 rank 服务总耗时 {value["e2e_ms"]:.2f} ms</p><pre>{esc(value["answer"])}</pre></div>')
            batches.append(f'<section class="case"><h2>{esc(prompt["id"])} <small>group {pair["group"]} · rank {prompt["rank"]} · '
                           f'{prompt["prompt_tokens"]} prompt tokens</small></h2><details><summary>查看完整对话输入</summary>{messages}</details>'
                           f'<div class="answers">{"".join(answers)}</div></section>')
    if not batches:
        batches.append('<p>本文件没有 repeat=0 的回答；统计图仍包含全部测量。</p>')
    image_data = base64.b64encode(image_bytes).decode("ascii")
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3 EP 对话：Baseline / Expanded Drop</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5fa;color:#1b2b40;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1480px;margin:auto;padding:32px 26px}}h1{{line-height:1.25;font-size:30px}}h2{{font-size:20px}}h3{{font-size:17px}}
small,.metrics{{color:#58697d;font-size:13px}}.status{{padding:12px 16px;background:{'#e5f2ea' if meta['pretrained'] else '#fff0c4'};border-radius:10px}}
.note{{padding:16px;background:#e8eef8;border-left:4px solid #3864ab}}.cards{{display:flex;gap:16px;margin:24px 0;flex-wrap:wrap}}
.card{{padding:16px 22px;border:1px solid #d7e1ed;border-radius:12px;background:white;flex:1;min-width:240px}}.card strong{{display:block;font-size:30px}}
.figure,.case{{background:white;padding:22px;border:1px solid #d7e1ed;border-radius:14px;margin:22px 0}}.figure img{{width:100%;height:auto}}
.answers{{display:grid;grid-template-columns:1fr 1fr;gap:22px}}.answer{{min-width:0}}.answer+ .answer{{border-left:1px solid #d7e1ed;padding-left:22px}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.7 ui-monospace,Consolas,monospace}}details{{padding:10px 14px;background:#f5f7fb;border-radius:8px}}summary{{cursor:pointer}}
footer{{color:#58697d}}@media(max-width:800px){{main{{padding:20px 12px}}.answers{{grid-template-columns:1fr}}.answer+ .answer{{border-left:0;border-top:1px solid #d7e1ed;padding:16px 0 0}}}}
</style></head><body><main><h1>Qwen3 对话对比 · Baseline / Expanded Drop</h1>
<p class="status">{esc(status)} · EP{meta['world_size']} · {esc(meta['model'])} · γ={esc(meta['gamma'])}</p>
<p class="note">{esc(policy)}</p><p>Baseline 使用相同专家并行实现、原始 Qwen top-k 权重、不扩展也不丢弃路由。双方使用相同输入和 greedy decoding。生成长度、EOS 时机可能不同；较快或更接近 baseline 不等于质量更好。这里的完成耗时比不能作为固定工作量下的加速结论；固定输入的性能比较请使用 ep_bench / ep_report。</p>
<div class="cards">{cards}</div><p>以上是 {summary['pair_count']} 个相同 group / repeat 的比值中位数。&gt;1 表示 ED 更快或吞吐更高。prefill 包含首 token 的 forward、argmax 与 CUDA 同步，不含模型加载、输入分词和文本解码，不能直接当作用户端完整 TTFT。</p>
<div class="figure"><img alt="Baseline 与 Expanded Drop 的配对耗时、吞吐、长度和显存对比" src="data:image/png;base64,{image_data}">
<p class="metrics">仅活跃输出步骤计入 decode 均值；不同 rank 提前 EOS 后为通信同步继续执行的工作不增加 useful tokens。服务总耗时包含这些同步工作；回答完成时间单独展示。峰值是 PyTorch allocated 显存，不是整卡占用。{esc(meta.get('timing_note', ''))}</p></div>
<p>下方展示 repeat=0。人工检查事实与计算是否正确、是否遵循指令、上下文是否保留，以及遗漏/重复内容。需要准确率结论时，应另用有标准答案的数据集；此报告不自动打分。</p>
{''.join(batches)}<footer>离线自包含报告；原始数据保留全部 repeats。其他导出：chat_comparison.png、chat_comparison.svg、chat_comparison.csv、chat_summary.json。</footer>
</main></body></html>'''


def generate_report(input_path, output_dir):
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    summary, rows, paired = summarize(data)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    draw(paired, summary["metadata"], directory)
    with (directory / "chat_comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (directory / "chat_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (directory / "index.html").write_text(render_html(summary, paired, (directory / "chat_comparison.png").read_bytes()), encoding="utf-8")
    return directory / "index.html"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="ep_chat JSON result")
    parser.add_argument("--output", type=Path, default=Path("results/ep_chat_report"))
    args = parser.parse_args(argv)
    print(generate_report(args.input, args.output).resolve())


if __name__ == "__main__":
    main()
