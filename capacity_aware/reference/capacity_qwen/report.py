"""Render measured layer results to a Chinese Markdown report and PNG chart."""
import argparse
import csv
import json
from pathlib import Path


def render(input_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(input_path)
    report = json.loads(path.read_text(encoding="utf-8"))
    metadata = report["metadata"]
    lines = ["# RTX 5080 / Qwen3 MoE 首层实验", "",
             f"模型：`{metadata['model']}`；commit：`{metadata['revision']}`。",
             f"设备：{metadata['gpu']}；PyTorch {metadata['torch']}；Transformers {metadata['transformers']}。",
             f"路由权重：`{metadata['normalization']}`；重复测量 {metadata['repeats']} 次，表中为中位数。", "",
             "真实预训练 embedding、首层 attention 和专家权重；输入为固定文本。计时仅含 router 和 MoE MLP。",
             "这是单层、单卡实验；层输出相对误差不能替代完整模型的准确率或困惑度。最大负载比是代理指标，不能当成多卡加速比。", ""]
    csv_rows = []
    fig, axes = plt.subplots(len(report["results"]), 3, figsize=(16, 4.5 * len(report["results"])), squeeze=False)
    for index, result in enumerate(report["results"]):
        tokens = result["tokens"]
        lines += [f"## {tokens} tokens", "",
                  "| 方法 | γ | 容量 | 最大专家负载 | 原 top-k 丢弃 | 零专家 token | MLP 耗时 ms | 相对 Qwen 误差 | 相对同模式基线误差 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in result["rows"]:
            stats = row["stats"]
            label = row["method"] if row["method"] != "baseline" else f"baseline/{row['backend']}"
            gamma = row["capacity_factor"]
            lines.append(f"| {label} | {gamma if gamma is not None else '—'} | {stats['capacity'] if stats['capacity'] is not None else '—'} "
                         f"| {stats['max_load']} | {stats['original_topk_drop_fraction']:.2%} "
                         f"| {stats['zero_expert_fraction']:.2%} | {row['timing']['median_ms']:.3f} "
                         f"| {row['relative_l2_vs_qwen']:.4f} | {row['relative_l2_vs_mode_baseline']:.4f} |")
            csv_rows.append({"tokens": tokens, "method": label, "gamma": gamma, "capacity": stats["capacity"],
                             "max_load": stats["max_load"], "cv_load": stats["cv_load"],
                             "original_topk_drop_fraction": stats["original_topk_drop_fraction"],
                             "zero_expert_fraction": stats["zero_expert_fraction"],
                             "mean_experts_per_token": stats["mean_experts_per_token"],
                             "median_ms": row["timing"]["median_ms"], "relative_l2_vs_qwen": row["relative_l2_vs_qwen"],
                             "relative_l2_vs_mode_baseline": row["relative_l2_vs_mode_baseline"]})
        reference = next(r for r in result["rows"] if r["method"] == "baseline" and r["backend"] == "reference")
        for method, color in [("td", "#146cb5"), ("ed", "#e27a25")]:
            rows = sorted([r for r in result["rows"] if r["method"] == method], key=lambda r: r["capacity_factor"])
            if not rows:
                continue
            xs = [r["capacity_factor"] for r in rows]
            for ax, ys in zip(axes[index], [
                [r["stats"]["max_load"] for r in rows],
                [r["timing"]["median_ms"] for r in rows],
                [r["relative_l2_vs_mode_baseline"] for r in rows],
            ]):
                ax.plot(xs, ys, "o-", label=method.upper(), color=color)
        axes[index, 0].axhline(reference["stats"]["max_load"], linestyle="--", color="#555", label="Baseline")
        axes[index, 1].axhline(reference["timing"]["median_ms"], linestyle="--", color="#555", label="Reference baseline")
        for ax, title in zip(axes[index], ["Maximum expert token load", "Measured MLP wall time (ms)", "Relative L2 error vs mode baseline"]):
            ax.set_title(f"{tokens} tokens: {title}")
            ax.set_xlabel("Capacity factor gamma")
            ax.grid(alpha=0.25)
            ax.legend()
        lines += ["", "注意：ED 的候选是 top-k 与所有本地专家的并集；单卡时所有 128 个专家均本地，因此每个 token 保留的专家数可以超过 8。", ""]
    if "peak_allocated_gib" in metadata:
        lines += [f"PyTorch 峰值显存分配：{metadata['peak_allocated_gib']:.2f} GiB（不含桌面和其他进程）。", ""]
    lines += ["## 数据与复现", "", f"文本 SHA256：`{metadata['text_sha256']}`。",
              "完整逐专家负载、每次计时和误差见同目录 JSON；表格另存 CSV。", "",
              "[论文 v5](https://arxiv.org/html/2503.05066v5)；[Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-30B-A3B)。", ""]
    output = path.with_suffix(".md")
    output.write_text("\n".join(lines), encoding="utf-8")
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"Report: {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="results/layer_benchmark.json")
    render(parser.parse_args().input)
