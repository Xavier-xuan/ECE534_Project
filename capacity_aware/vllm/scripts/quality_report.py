"""Lock the fastest eligible validation configuration and report its held-out score."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
from pathlib import Path
from statistics import median


MIN_CORRECT = 439
GED = ("rank_ed", "final_ed", "top4_ed", "top4_final_ed")
STOCK = {"native": 8, "native_k4": 4}
CASES = [(p, g, 1, 1/16) for p in GED for g in (.5, 1., 1.5, 2.)]
CASES += [("local_ed", 2., 1, 0.)] + [(p, 1., 1, 0.) for p in STOCK]


def key(c):
    return c[0] if c[0] in STOCK else f"{c[0]}-g{c[1]:g}"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, data):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def write_json(path, obj, immutable=False):
    if immutable and path.exists():
        require(read(path) == obj, f"{path.name} differs from the locked run. Use a fresh campaign directory.")
    else:
        write(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def identify(folder):
    if not (folder/"protocol.json").exists():
        unexpected = [p for p in folder.iterdir() if p.name not in (".active.lock","validation")]
        require(not unexpected and not any((folder/"validation").glob("*")),
                f"{folder} contains files from another run and no quality protocol. Choose an empty directory.")
    root = Path(os.environ["DROP_ROOT"])
    plugin = hashlib.sha256()
    sources = sorted((root/"runtime"/"vllm_global_drop").glob("*.py"))
    require(sources, "Installed plugin missing")
    for source in sources:
        plugin.update(source.name.encode() + b"\0" + source.read_bytes())
    evaluation = Path(os.environ["PROJECT_DIR"])/"capacity_qwen"
    scripts = [root/"scripts"/s for s in ("run_obqa.py", "quality_report.py", "quality.sh")]
    scripts += [evaluation/name for name in ("native_obqa.py","ep_openbookqa.py","openbookqa_data.py")]
    protocol = dict(plugin_sha256=plugin.hexdigest(),
                    script_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},
                    cases=[list(c) for c in CASES], min_correct=MIN_CORRECT, batch_size=64, warmup=5, repeats=5)
    write_json(folder/"protocol.json", protocol, immutable=True)


def load_receipt(folder, split, case, manifest, protocol):
    path = folder/split/(key(case)+".json")
    r = read(path)
    p,g,groups,cutoff = case
    require((r["policy"], r["gamma"], r["groups"], r["min_weight"]) == case, f"Configuration mismatch: {path}")
    require(manifest["split"] == split and r["provenance"] == {k:v for k,v in manifest.items() if k!="rows"},
            f"Provenance mismatch: {path}")
    require(len(manifest["rows"]) == 500 and len({v["id"] for v in manifest["rows"]}) == 500, "Incomplete split")
    gold = [(x["id"],x["answer"]) for x in manifest["rows"]]
    preds = r["predictions"]
    require(r["n"] == 500 and [(x["id"],x["answer"]) for x in preds] == gold, "Predictions do not match the split")
    require(all(x["prediction"] in ("A","B","C","D") for x in preds)
            and sum(x["prediction"]==x["answer"] for x in preds) == r["correct"], "Accuracy mismatch")
    if "repeat_correct" in r:
        counts = r["repeat_correct"]
        require(isinstance(counts,list) and len(counts)==5 and counts[0]==r["correct"]
                and all(isinstance(x,int) and 0<=x<=500 for x in counts), "Invalid per-repeat correct counts")
    require((r["batch_size"],r["warmup"],r["repeats"],r["effective_k"]) == (64,5,5,STOCK.get(p,8)),
            "Unexpected batch, timing or expert count")
    config = r["config"]
    expected = dict(dtype="bfloat16", tensor_parallel_size=4, data_parallel_size=1, enable_expert_parallel=True,
                    enforce_eager=True, enable_prefix_caching=False, max_num_seqs=64)
    require(all(config.get(k)==v for k,v in expected.items()) and len(r["gpus"]) == 4
            and r["vllm"].split("+")[0] == "0.11.0", "Unexpected engine configuration")
    times = r["timings_ms"]
    require(len(times)==8 and all(len(b)==5 and all(math.isfinite(t) and t>0 for t in b) for b in times),
            "Incomplete API timing samples")
    ms = sum(median(b) for b in times)
    require(math.isclose(r["total_ms"], ms) and math.isclose(r["qps"], 500000/ms), "Throughput mismatch")
    require(r["plugin_sha256"] == protocol["plugin_sha256"], "Mismatched plugin")
    if p in STOCK:
        require(r["worker_audit"]==[] and r["replay"] is None, "Stock engine unexpectedly used custom routing")
    else:
        audits = sorted(r["worker_audit"], key=lambda a:a["rank"])
        require([a["rank"] for a in audits]==list(range(4)) and all(
            (a["policy"],a["gamma"],a["groups"],a["min_weight"],a["first_expert"],a["local_experts"],a["total_layers"])
                == (p,g,groups,cutoff,32*i,32,48) for i,a in enumerate(audits)), "Missing worker forward evidence")
        require(sorted(a["rank"] for a in r["replay"]["per_rank"])==list(range(4)), "Missing replay rank")
    return r


def runtime(r):
    return {**{k:r[k] for k in ("plugin_sha256","vllm","torch","cuda","config","gpus")},
            **{k:r["provenance"][k] for k in ("revision","checkpoint_index_sha256","config_sha256","label_ids")}}


def line(r):
    replay = r["replay"]
    row = dict(policy=r["policy"], gamma=(None if r["policy"] in STOCK else r["gamma"]),
                questions_per_second=r["qps"], correct=r["correct"], accuracy_pct=r["correct"]/5,
                eligible=r["correct"]>=MIN_CORRECT, experts_per_observed_token=(replay["experts_per_observed_token"]
                    if replay else r["effective_k"]), replay_coverage=(replay["coverage"] if replay else None),
                repeat_prediction_disagreements=r["repeat_prediction_disagreements"], job=r["job"], host=r["host"])
    row["repeat_correct"] = r.get("repeat_correct")
    return row


def select(folder):
    manifest = read(folder/"validation"/"manifest.json")
    protocol = read(folder/"protocol.json")
    receipts = [(c,load_receipt(folder,"validation",c,manifest,protocol)) for c in CASES]
    controls = runtime(receipts[0][1])
    require(all(runtime(r)==controls for _,r in receipts), "Mixed runtime or hardware across validation conditions")
    require(len({(r["job"],r["host"]) for _,r in receipts})==1, "Validation must use a single allocation and host")
    # Full precision throughput. If equal, prefer more correct answers, then the stable configuration ID.
    ranked = sorted(receipts,key=lambda cr:(-cr[1]["qps"], -cr[1]["correct"], key(cr[0])))
    eligible = [(c,r) for c,r in ranked if r["correct"] >= MIN_CORRECT]
    eligible_ged = [c for c,_ in eligible if c[0] in GED]
    winner = eligible[0][0] if eligible else None
    chosen = dict(winner=list(winner) if winner else None, best_eligible_ged=list(eligible_ged[0]) if eligible_ged else None,
                  required_correct=MIN_CORRECT, evaluated=len(ranked), eligible=len(eligible), controls=controls,
                  validation_sha256={key(c):hashlib.sha256((folder/"validation"/(key(c)+".json")).read_bytes()).hexdigest()
                                     for c,_ in receipts})
    write_json(folder/"selection.json",chosen,immutable=True)
    native = next(r for c,r in receipts if c[0]=="native")
    local = next(r for c,r in receipts if c[0]=="local_ed")
    current = {c[1]: r for c,r in receipts if c[0]=="rank_ed"}
    lines = [dict(**line(r),speedup_vs_native_top8=r["qps"]/native["qps"],
                  accuracy_delta_vs_native_pp=(r["correct"]-native["correct"])/5,
                  speedup_vs_local_ed_g2=r["qps"]/local["qps"],
                  speedup_vs_rank_ed_same_gamma=(r["qps"]/current[c[1]]["qps"] if c[0] in GED else None))
             for c,r in ranked]
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(lines[0]))
    writer.writeheader()
    writer.writerows(lines)
    write(folder/"validation.csv",buf.getvalue())
    print(buf.getvalue(),end="")
    print("Validation winner:", key(winner) if winner else "none met 439/500; test skipped")
    print("Best qualifying GED:", key(eligible_ged[0]) if eligible_ged else "none")
    if not eligible:
        write_json(folder/"test_summary.json",dict(status="skipped",reason="No validation configuration reached 439/500."))
    return chosen


def finish(folder):
    selection = read(folder/"selection.json")
    c = tuple(selection["winner"])
    require(c in CASES,"Invalid locked configuration")
    manifest = read(folder/"test"/"manifest.json")
    r = load_receipt(folder,"test",c,manifest,read(folder/"protocol.json"))
    require(runtime(r)==selection["controls"], "Test runtime or model differs from validation")
    valid_path = folder/"validation"/(key(c)+".json")
    require(hashlib.sha256(valid_path.read_bytes()).hexdigest()==selection["validation_sha256"][key(c)],
            "Winner's validation receipt changed after selection")
    validation = read(valid_path)
    write_json(folder/"test_summary.json",dict(status="completed",configuration=list(c),
               validation=line(validation),test=line(r)))
    print(f"Held-out {key(c)}: {r['correct']}/500 ({r['correct']/5:.1f}%), {r['qps']:.2f} questions/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("identity","plan","verify","select","winner","finish"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("split",nargs="?",choices=("validation","test"))
    parser.add_argument("name",nargs="?")
    a = parser.parse_args()
    if a.action=="identity":
        identify(a.folder)
    elif a.action=="plan":
        cases = list(CASES)
        random.Random(a.folder.name).shuffle(cases)
        for c in cases:
            print(*c,key(c))
    elif a.action=="verify":
        c = next(c for c in CASES if key(c)==a.name)
        load_receipt(a.folder,a.split,c,read(a.folder/a.split/"manifest.json"),read(a.folder/"protocol.json"))
    elif a.action=="select":
        select(a.folder)
    elif a.action=="winner":
        c = read(a.folder/"selection.json")["winner"]
        if c is not None:
            print(*c,key(c))
    else:
        finish(a.folder)


if __name__ == "__main__":
    main()
