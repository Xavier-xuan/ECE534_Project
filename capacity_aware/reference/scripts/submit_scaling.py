#!/usr/bin/env python3
"""Preview or submit real Perlmutter topologies. GPU counts are TOTAL counts."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess


REQUESTED = [(n, g) for n in (1, 2) for g in (4, 8, 16)]
PERLMUTTER = [(1, 4), (2, 4), (2, 8), (4, 16)]


def topology(nodes, total):
    if nodes < 1 or total < 1 or total % nodes:
        raise ValueError("Total GPUs must be divisible by nodes")
    local = total // nodes
    if local > 4:
        raise ValueError(f"{nodes} node(s), {total} total GPUs requires {local} GPUs/node; Perlmutter has 4")
    if total > 32 or 128 % total:
        raise ValueError("EP degree must divide 128 and be at most 32")
    return {"nodes": nodes, "total_gpus": total, "gpus_per_node": local}


def sbatch_command(case, project, account, qos, time_limit, smoke, constraint="gpu&hbm80g"):
    return ["sbatch", "--parsable", f"--account={account}", f"--constraint={constraint}",
            f"--qos={qos}", f"--time={time_limit}", f"--nodes={case['nodes']}",
            f"--ntasks={case['nodes']}", "--ntasks-per-node=1",
            f"--gpus-per-node={case['gpus_per_node']}", "--cpus-per-task=128",
            f"--job-name=qwen-{case['nodes']}n-{case['total_gpus']}g",
            f"--chdir={project}", f"--output={project / 'logs'}/scaling-%j.log",
            "--export=ALL,SCALING_NODES={nodes},GPUS_PER_NODE={gpus_per_node},SMOKE_ONLY={smoke}".format(**case, smoke=int(smoke)),
            str(project / "scripts" / "scaling.sbatch")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", choices=("perlmutter", "requested"), default="perlmutter")
    parser.add_argument("--case", nargs=2, type=int, metavar=("NODES", "TOTAL_GPUS"))
    parser.add_argument("--account", default="m4431_g", help="Existing project account; override if needed")
    parser.add_argument("--qos", default="regular")
    parser.add_argument("--time", default="02:00:00")
    parser.add_argument("--constraint", choices=("gpu&hbm80g", "gpu&hbm40g", "gpu"), default="gpu&hbm80g",
                        help="Use identical 80GB A100s by default for comparable scaling")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--submit", action="store_true", help="Without this flag only print the plan")
    parser.add_argument("--plan-output", type=Path, help="Optional JSON plan destination")
    args = parser.parse_args(argv)
    project = Path(__file__).resolve().parent.parent
    cases = [tuple(args.case)] if args.case else (REQUESTED if args.matrix == "requested" else PERLMUTTER)
    plan = {"cluster": "Perlmutter", "gpu_count_semantics": "total",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "cases": []}
    for nodes, total in cases:
        try:
            case = topology(nodes, total)
            case["command"] = sbatch_command(case, project, args.account, args.qos, args.time, args.smoke_only, args.constraint)
            case["status"] = "ready"
            print(shlex.join(case["command"]))
        except ValueError as exc:
            case = {"nodes": nodes, "total_gpus": total, "status": "unsupported", "reason": str(exc)}
            print("UNSUPPORTED:", str(exc))
        plan["cases"].append(case)
    if args.plan_output:
        args.plan_output.parent.mkdir(parents=True, exist_ok=True)
        args.plan_output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if not args.submit:
        return
    if any(c["status"] != "ready" for c in plan["cases"]):
        parser.error("Unsupported cases present; no jobs submitted. Use --matrix perlmutter or a valid --case.")
    if os.name != "posix":
        parser.error("Submit on the Perlmutter login node, not Windows")
    required = ["VENV_PATH"] + ([] if args.smoke_only else ["MODEL_SNAPSHOT"])
    if any(not os.environ.get(k) for k in required):
        parser.error("Export " + ", ".join(required) + " first")
    if not os.environ.get("RESULT_ROOT") and not os.environ.get("SCRATCH"):
        parser.error("Export RESULT_ROOT or SCRATCH")
    if not Path(os.environ["VENV_PATH"], "bin", "python").is_file():
        parser.error("VENV_PATH/bin/python does not exist")
    if not args.smoke_only and not Path(os.environ["MODEL_SNAPSHOT"], "config.json").is_file():
        parser.error("MODEL_SNAPSHOT/config.json does not exist")
    if os.environ.get("PROJECT_DIR") and Path(os.environ["PROJECT_DIR"]).resolve() != project:
        parser.error("PROJECT_DIR points to another source tree; unset it or use this package directory")
    (project / "logs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt = project / "logs" / f"submissions-{stamp}.json"
    try:
        for case in plan["cases"]:
            result = subprocess.run(case["command"], check=True, text=True, capture_output=True)
            case["job_id"] = result.stdout.strip()
            case["status"] = "submitted"
            print(f"Submitted {case['nodes']}n/{case['total_gpus']}g: {case['job_id']}")
    finally:
        receipt.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print("Submission record:", receipt)


if __name__ == "__main__":
    main()
