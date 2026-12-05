"""Merge a completed custom gamma sweep and the two native engine runs."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
import statistics

from .openbookqa_report import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--engines", nargs="+", choices=["vllm", "sglang"], default=["vllm","sglang"],
                   help="Native engines to include. A complete JSON is required for each selected engine.")
    args = p.parse_args()
    root = args.directory
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))
    manifest = load(root / "manifest.json")
    files = list((root / "custom").glob("ep4*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one custom sweep, found {len(files)}")
    data = load(files[0])
    s = summarize(data)
    m = data["metadata"]
    if not (m["completed"] and m["pretrained"] and m["world_size"] == 4 and m["batch_size_per_rank"] == 64):
        raise ValueError("Expected a complete pretrained EP4 B64 run")
    rows = []
    for rank in m["source_per_rank"]:
        for k in ("revision", "dataset_sha256", "config_sha256", "checkpoint_index_sha256", "tokenized_inputs_sha256", "label_ids"):
            if rank["label_token_ids" if k=="label_ids" else k] != manifest[k]:
                raise ValueError(f"Custom/native manifest mismatch: {k}")
    answers = [(r["id"],r["answer"]) for r in manifest["rows"]]
    if answers != [(r["id"],r["answer_key"]) for r in data["results"][0]["predictions"]]:
        raise ValueError("Dataset question order differs")
    def row(engine, method, gamma, correct, ms, scope, host, gpu):
        return dict(engine=engine, method=method, gamma=gamma, correct=correct, accuracy_pct=correct/5,
                    sweep_ms=ms, questions_per_second=500000/ms, timing_scope=scope, host=host, gpu=gpu)
    for r in s["comparisons"]:
        env=m["environments"][0]
        rows.append(row("custom",r["method"],r["gamma"],r["correct"],r["total_ms"],"EP forward + scoring",env["hostname"],env["gpu"]))
    native_rows = []
    for engine in dict.fromkeys(args.engines):
        d = load(root / f"{engine}.json")
        if d["schema"] != "native_obqa_v1" or not d["completed"] or d["engine"]!=engine:
            raise ValueError("Invalid engine result")
        if d["provenance"] != {k:v for k,v in manifest.items() if k!="rows"}:
            raise ValueError("Native run used a different manifest")
        if answers != [(r["id"],r["answer"]) for r in d["predictions"]]:
            raise ValueError("Engine question order differs")
        samples=d["batch_repeat_ms"]
        if len(samples)!=2 or d["warmup"]!=m["warmup"] or any(len(batch)!=m["timing_repeats"] or any(not math.isfinite(t) or t<=0 for t in batch) for batch in samples):
            raise ValueError("Native timing samples differ from custom repeat protocol")
        ms=sum(map(statistics.median,samples))
        correct=sum(r["answer"]==r["prediction"] for r in d["predictions"])
        rows.append(row(engine+" "+d["engine_version"],"native top-8",None,correct,ms,"offline engine API",d["host"],d["gpus"][0]))
        native_rows.append(rows[-1])
    with (root/"final_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import matplotlib.pyplot as plt
    fig, (a,b)=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for method in dict.fromkeys(r["method"] for r in rows if r["engine"]=="custom"):
        group=sorted([r for r in rows if r["method"]==method],key=lambda r:r["gamma"] or 0)
        a.plot([r["questions_per_second"] for r in group],[r["accuracy_pct"] for r in group],marker="o",label=method)
        for r in group:
            if r["gamma"] is not None: a.annotate(f"{r['gamma']:g}",(r["questions_per_second"],r["accuracy_pct"]),fontsize=7)
    a.set(title="Custom EP4 sweep",xlabel="Questions/s (forward + scoring)",ylabel="OpenBookQA accuracy (%)")
    a.legend(fontsize=7)
    bars=b.bar([r["engine"] for r in native_rows],[r["questions_per_second"] for r in native_rows])
    b.bar_label(bars,labels=[f"{r['questions_per_second']:.1f} q/s\n{r['accuracy_pct']:.1f}% acc" for r in native_rows])
    b.margins(y=.2); b.set(title="Native BF16 top-8 engines",ylabel="Questions/s (offline engine API)")
    fig.savefig(root/"final_comparison.png",dpi=150); plt.close(fig)
    table="".join("<tr>"+"".join(f"<td>{escape(str(round(v,3) if isinstance(v,float) else '—' if v is None else v))}</td>" for v in r.values())+"</tr>" for r in rows)
    html='<meta charset="utf-8"><h1>OpenBookQA · final comparison</h1><p>500 questions, 4 GPUs, groups of 256 and 244. Native engines schedule batches internally. Timers exclude engine startup. Timing scopes differ across stacks.</p><img width="950" src="final_comparison.png"><table border="1"><tr>'+''.join(f"<th>{k}</th>" for k in rows[0])+"</tr>"+table+"</table>"
    absent = [name for name in ("vllm","sglang") if name not in args.engines]
    if absent:
        html = html.replace("<img ", "<p>Native engine(s) outside this report: "+", ".join(absent)+".</p><img ", 1)
    (root/"index.html").write_text(html,encoding="utf-8")
    print(root/"index.html")


if __name__=="__main__":
    main()
