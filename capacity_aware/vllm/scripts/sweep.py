"""Complete and compare the four-GPU OpenBookQA validation grid."""
import argparse
import csv
import hashlib
import io
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from quality_report import STOCK, key, line, load_receipt, read, runtime, write, write_json

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
SEED = ROOT / "archive"
GAMMAS = (.5, .75, 1., 1.25, 1.5, 1.75, 2.)
GED = ("rank_ed", "final_ed", "top4_ed", "top4_final_ed")
DEFAULT = ("local_ed", "fast_local_ed", "rank_local_ed", *GED, "striped_ed", "td", "global_ed")
EXTRA = ("fast_exec_ed", "fast_route_ed", "fast_ed", "tile_ed", "tile_anchor_ed")
ZERO_CUTOFF = {"td", "local_ed", "fast_local_ed", "global_ed", *STOCK}


def matrix(policies, gammas):
    cases = [(p, 1., 1, 0.) for p in STOCK]
    for gamma in gammas:
        chunk = [(p, gamma, 1, 0. if p in ZERO_CUTOFF else 1/16) for p in policies]
        random.Random(f"obqa-{gamma}").shuffle(chunk)
        cases.extend(chunk)
    return cases


def check_sources(protocol):
    sources = ROOT / "runtime"
    plugin = hashlib.sha256()
    for path in sorted((sources / "vllm_global_drop").glob("*.py")):
        plugin.update(path.name.encode() + b"\0" + path.read_bytes())
    if plugin.hexdigest() != protocol["plugin_sha256"]:
        raise ValueError("Plugin differs from the archived four-GPU campaign.")
    for path in (SCRIPTS/"run_obqa.py", SCRIPTS/"quality_report.py", ROOT.parent/"reference/capacity_qwen/native_obqa.py"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["script_hashes"][path.name]:
            raise ValueError(f"Evaluator differs from the archived campaign: {path}")


def collect(cases, out, paired, manifest, protocol, reference):
    available = {}
    for case in cases:
        name = key(case)
        for directory in ([out] if paired else [out, SEED]):
            if not (directory/"validation"/(name + ".json")).is_file():
                continue
            receipt = load_receipt(directory, "validation", case, manifest, protocol)
            if runtime(receipt) != reference or len(receipt["repeat_correct"]) != 5:
                raise ValueError(f"Runtime, hardware or timing protocol mismatch in {name}.")
            if paired and str(receipt["job"]) != paired:
                raise ValueError(f"Wrong allocation in {name}.")
            available[name] = receipt
            break
    return available


def qps(receipt):
    return 1000 * receipt["n"] * receipt["repeats"] / sum(map(sum, receipt["timings_ms"]))


def save_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(path, buf.getvalue().replace("\r\n", "\n"))


def report(cases, available, out):
    rows, missing = [], []
    for case in cases:
        name = key(case)
        receipt = available.get(name)
        if not receipt:
            missing.append(name)
            continue
        row = line(receipt)
        row["policy"] = case[0]
        row["min_weight"] = case[3]
        row["qps_batch_medians"] = row.pop("questions_per_second")
        row["qps_all_timed"] = qps(receipt)
        row["first_correct_ge_439"] = row.pop("eligible")
        row["min_repeat_accuracy_pct"] = min(row["repeat_correct"])/5
        row["all_repeats_above_70pct"] = min(row["repeat_correct"]) > 350
        for policy in ("native", "local_ed", "fast_local_ed", "rank_local_ed"):
            other = available.get(policy if policy in STOCK else f"{policy}-g{case[1]:g}")
            if case[0] in STOCK and policy not in STOCK:
                other = None
            row[f"speedup_vs_{policy}"] = qps(receipt)/qps(other) if other else None
            row[f"same_job_host_vs_{policy}"] = (
                (other["job"],other["host"]) == (receipt["job"],receipt["host"]) if other else None)
        replay = receipt["replay"]
        for phase in ("route", "experts", "reduce"):
            row[f"replay_max_rank_{phase}_ms"] = (
                max(r["stage_ms"][phase] for r in replay["per_rank"]) if replay else None)
        rows.append(row)
    if rows:
        save_csv(out/"comparison.csv", rows)
    eligible = [r for r in rows if r["policy"] in GED and r["all_repeats_above_70pct"]]
    by_gamma = []
    for g in sorted({case[1] for case in cases if case[0] not in STOCK}):
        measured = [r for r in rows if r["gamma"] == g]
        fastest = max(measured, key=lambda r:r["qps_all_timed"], default=None)
        good = max((r for r in eligible if r["gamma"] == g), key=lambda r:r["qps_all_timed"], default=None)
        by_gamma.append(dict(gamma=g, measured=len(measured),
                             requested=sum(c[0] not in STOCK and c[1] == g for c in cases),
                             fastest_capacity_policy=fastest["policy"] if fastest else None,
                             fastest_capacity_qps=fastest["qps_all_timed"] if fastest else None,
                             best_GED_above_70_policy=good["policy"] if good else None,
                             best_GED_above_70_qps=good["qps_all_timed"] if good else None,
                             best_GED_min_accuracy_pct=good["min_repeat_accuracy_pct"] if good else None))
    if by_gamma:
        save_csv(out/"by_gamma.csv", by_gamma)
    best = max(eligible, key=lambda r:r["qps_all_timed"], default=None)
    summary = dict(completed=len(rows), requested=len(cases), complete=not missing, missing=missing,
                   best_observed_protected_or_rank_GED_above_70pct=best)
    write_json(out/"summary.json", summary)
    print(f"{len(rows)}/{len(cases)} verified, {len(missing)} pending. Reports: {out}", flush=True)
    return missing


def run_case(case, out):
    p, gamma, groups, cutoff = case
    name = key(case)
    attempt = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=out/"attempts"))
    audit = attempt/"audit"
    audit.mkdir()
    env = dict(os.environ, QWEN_ED_POLICY=p, QWEN_ED_GAMMA=str(gamma),
               QWEN_ED_GROUPS=str(groups), QWEN_ED_MIN_WEIGHT=str(cutoff),
               QWEN_ED_AUDIT_DIR=str(audit))
    cmd = ["srun", "--nodes=1", "--ntasks=1", "--cpus-per-task=128", "--gpus-per-node=4",
           "--cpu-bind=cores", "--gpu-bind=none", "--kill-on-bad-exit=1",
           sys.executable, str(SCRIPTS/"run_obqa.py"), "--v2-replay",
           "--snapshot", env["MODEL_SNAPSHOT"], "--manifest", str(SEED/"validation/manifest.json"),
           "--output", str(attempt/(name+".json")), "--limit", "500", "--batch-size", "64",
           "--warmup", "5", "--repeats", "5"]
    print(f"Running {name}. Log: {attempt/'engine.log'}", flush=True)
    with (attempt/"engine.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                       stdin=subprocess.DEVNULL)
    return attempt/(name+".json")


def execute(args, cases, out, available, manifest, protocol, reference):
    (out/"attempts").mkdir(exist_ok=True)
    (out/"validation").mkdir(exist_ok=True)
    report(cases, available, out)
    done = 0
    for case in cases:
        name = key(case)
        if name in available:
            continue
        path = run_case(case, out)
        # Validate in the attempt before atomically publishing a reusable result.
        staging = path.parent/"validation"
        staging.mkdir()
        path.replace(staging/path.name)
        record = load_receipt(path.parent, "validation", case, manifest, protocol)
        if (runtime(record) != reference or str(record["job"]) != os.environ["SLURM_JOB_ID"]
                or len(record["repeat_correct"]) != 5):
            raise ValueError(f"Unexpected runtime or allocation: {path.parent}")
        (staging/path.name).replace(out/"validation"/path.name)
        available[name] = record
        report(cases, available, out)
        done += 1
        if done == args.max_new:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run", "report"])
    parser.add_argument("--gammas", nargs="+", type=float, default=GAMMAS, choices=GAMMAS)
    parser.add_argument("--policies", nargs="+", default=DEFAULT, choices=(*DEFAULT, *EXTRA))
    parser.add_argument("--max-new", type=int, help="Stop after N newly completed configurations")
    parser.add_argument("--paired-job", help="Use a separate cohort for this allocation, including fresh controls")
    default_root = Path(os.environ["SCRATCH"])/"capacity-qwen3/results/ged_gamma_validation" if "SCRATCH" in os.environ else ROOT/"results"
    parser.add_argument("--out", type=Path, default=default_root)
    args = parser.parse_args()
    if args.max_new is not None and args.max_new <= 0:
        parser.error("--max-new must be positive")
    if args.paired_job and not args.paired_job.isdigit():
        parser.error("--paired-job expects a numeric Slurm allocation ID")
    cases = matrix(list(dict.fromkeys(args.policies)), sorted(set(args.gammas)))
    out = args.out.resolve() / (f"paired-{args.paired_job}" if args.paired_job else "missing")
    protocol = read(SEED/"protocol.json")
    manifest = read(SEED/"validation/manifest.json")
    reference = runtime(read(SEED/"validation/native.json"))
    check_sources(protocol)
    def inspect():
        return collect(cases, out, args.paired_job, manifest, protocol, reference)
    if args.action == "plan":
        available = inspect()
        for c in cases:
            print(f"{'done' if key(c) in available else 'missing':7s} {key(c)}")
        print(f"Total {len(cases)}, verified {len(available)}, missing {len(cases)-len(available)}")
        return
    if args.action == "run":
        job = os.getenv("SLURM_JOB_ID")
        if not job or (args.paired_job and args.paired_job != job) or os.getenv("SLURM_JOB_NUM_NODES","1") != "1":
            parser.error("Use a one-node four-GPU allocation matching the paired job ID.")
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "report" and os.name == "nt":
        report(cases, inspect(), out)
        return
    import fcntl
    with (out/".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, f"Campaign active. Live summary: {out/'summary.json'}\n")
        available = inspect()
        if args.action == "report":
            report(cases, available, out)
        else:
            execute(args, cases, out, available, manifest, protocol, reference)


if __name__ == "__main__":
    main()
