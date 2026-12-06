"""Fit CWH with native Top-8 or the unchanged GED reference, matching its ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cold_to_warm.cwh_v4.calibration import Batch, LAYERS, fit_layer, linear_owners
from cold_to_warm.cwh_v4.policy import read_policy, salt_for
from routing_control.combined import cwh_map_ids, ged_capacity, ged_route
from routing_control.cwh_capture import SPLITS, TRACE_VERSION


def prepare(dataset, output, timed, calibration, seed):
    records = [json.loads(s) for s in dataset.read_text().split("\n") if s.strip()]
    timed_prompts = {row["prompt"] for row in records[:timed]}
    spare = {}
    for row in records[timed:]:
        if row["prompt"] not in timed_prompts:
            spare.setdefault(row["prompt"], row)
    spare = list(spare.values())
    if len(records) < timed or len(spare) < calibration * 2:
        raise ValueError(f"Dataset needs {timed} timed rows plus {2 * calibration} distinct "
                         "prompts outside the timed prefix for CWH calibration")
    random.Random(seed).shuffle(spare)
    for split, rows in (("train", spare[:calibration]), ("holdout", spare[calibration:2*calibration])):
        (output / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output / "inputs.json").write_text(json.dumps({
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "timed_prompts": timed, "calibration_prompts_per_split": calibration, "seed": seed,
        **{split + "_sha256": hashlib.sha256((output / f"{split}.jsonl").read_bytes()).hexdigest()
           for split in ("train", "holdout")},
    }, indent=2) + "\n")


def load_source(path, split, rank, ep):
    result = {}
    previous = -1
    with path.open("rb") as stream:
        while stream.peek(1):
            header = np.load(stream, allow_pickle=False)
            if (header.ndim != 1 or len(header) != 3 + ep
                    or header[0] != TRACE_VERSION):
                raise ValueError(f"Unsynchronized trace format in {path}; rerun CWH calibration")
            _, phase, step, *shape = header.tolist()
            rows = np.load(stream, allow_pickle=False)
            if (header.dtype.kind not in "iu" or phase != SPLITS[split] or step <= previous
                    or min(shape) < 0 or rows.shape != (shape[rank], 145)):
                raise ValueError(f"Invalid CWH split, step, or geometry in {path}, step {step}")
            previous = step
            valid = rows[:, -1].astype(bool)
            ids = rows[:, 128:136].astype(np.int64)
            weights = rows[:, 136:144]
            if (ids[valid] < 0).any() or (ids[valid] >= 128).any():
                raise ValueError(f"Invalid stock Top-8 in {path}")
            # The torch oracle gathers logits even for padding; sanitize those IDs.
            ids[~valid] = 0
            weights[~valid] = 0
            result[step] = (shape, Batch(ids[valid], weights[valid], step, (
                torch.from_numpy(rows[:, :128]), torch.from_numpy(weights),
                torch.from_numpy(ids), torch.from_numpy(valid),
            )))
    return result


def aligned_groups(root, ep, split, layer, expected_steps=None):
    samples = [load_source(root / f"rank{rank}" / f"{split}_{layer:02d}.npyseq", split, rank, ep)
               for rank in range(ep)]
    steps = list(samples[0])
    for rank, sample in enumerate(samples[1:], 1):
        if list(sample) != steps:
            raise ValueError(f"Unsynchronized DP steps: {split}, layer {layer}, rank {rank}, "
                             f"rank 0={steps}, rank {rank}={list(sample)}")
    if len(steps) < 2 or (expected_steps is not None and len(steps) != expected_steps):
        raise ValueError(f"Incomplete CWH samples: {split}, layer {layer}, "
                         f"found {len(steps)}, expected {expected_steps or 'at least 2'}")
    groups = []
    for step in steps:
        signature = samples[0][step][0]
        if any(rank[step][0] != signature for rank in samples):
            raise ValueError(f"Unsynchronized DP capture: {split}, layer {layer}, step {step}")
        sources = [rank[step][1] for rank in samples]
        if not any(len(source.ids) for source in sources):
            raise ValueError(f"Empty CWH sample: {split}, layer {layer}, step {step}")
        groups.append(sources)
    return groups


def replay_batch(batch, rule, gamma, min_weight):
    if not len(batch.ids):
        return batch.ids
    logits, weights, ids, valid = batch.payload
    cwh = None if rule is None else (
        rule["cold"], rule["warm"], rule["hot"],
        int(rule["replica_fraction"] * (1 << 24)), salt_for(rule["layer"], 1),
    )
    if gamma is None:
        return batch.ids if cwh is None else cwh_map_ids(ids, cwh)[valid].numpy()
    return ged_route(logits, weights, ids, gamma=gamma, min_weight=min_weight,
                     cwh=cwh, valid_rows=valid)[1].numpy()


def fit(trace, policy, ep, ged_report=None):
    owners = linear_owners(ep)
    metadata = [json.loads((trace / f"rank{rank}" / "placement.json").read_text())
                for rank in range(ep)]
    gamma, min_weight = metadata[0]["gamma"], metadata[0]["min_weight"]
    capture_steps = metadata[0].get("capture_steps")
    capture_stride = metadata[0].get("capture_stride")
    if capture_steps is None or capture_stride is None:
        raise ValueError("Unsynchronized trace format; rerun CWH calibration")
    if ged_report is not None and gamma is None:
        raise ValueError("A GED report requires calibration with GED enabled")
    for rank, meta in enumerate(metadata):
        slots = 128 // ep
        local = [i % slots if owners[i] == rank else -1 for i in range(128)]
        if ((meta["rank"], meta["ep_size"], meta["gamma"], meta["min_weight"])
                != (rank, ep, gamma, min_weight)
                or meta.get("capture_steps") != capture_steps
                or meta.get("capture_stride") != capture_stride
                or set(meta["maps"]) != {str(layer) for layer in range(LAYERS)}
                or any(value != local for value in meta["maps"].values())):
            raise ValueError(f"Inconsistent settings or unsupported expert map at rank {rank}")

    def replay(batch, rule):
        return replay_batch(batch, rule, gamma, min_weight)

    start = time.monotonic()
    layers = []
    diagnostics = []
    schedule = None
    for layer in range(LAYERS):
        train = aligned_groups(trace, ep, "train", layer, capture_steps)
        holdout = aligned_groups(trace, ep, "holdout", layer, capture_steps)
        steps = ([group[0].call for group in train], [group[0].call for group in holdout])
        if schedule is None:
            schedule = steps
            if steps[0][-1] >= steps[1][0]:
                raise ValueError("Train and holdout CWH sample steps are not disjoint and ordered")
        elif steps != schedule:
            raise ValueError(f"CWH sample steps differ across layers at layer {layer}")
        stats = {} if ged_report is not None else None
        layers.append(fit_layer(layer, train, holdout, owners, replay, holdout_baseline=stats))
        if stats is not None:
            stats["source_calls_with_zero_capacity"] = sum(
                len(batch.ids) > 0 and ged_capacity(len(batch.ids), gamma) == 0
                for step in holdout for batch in step
            )
            diagnostics.append(stats)
    policy.write_text(json.dumps(dict(schema=2, target_ep_size=ep, gamma=gamma,
                                      min_weight=min_weight, fit_seconds=time.monotonic()-start,
                                      layers=layers), indent=2) + "\n")
    print(f"CWH: {sum(rule['enabled'] for rule in read_policy(policy).values())}/48 layers enabled")
    if ged_report is not None:
        ged_report.write_text(json.dumps(dict(
            source="CWH-off GED reference replay on held-out calibration inputs",
            ep_size=ep, gamma=gamma, min_weight=min_weight, layers=diagnostics,
        ), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("dataset", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("timed", type=int)
    prep.add_argument("calibration", type=int)
    prep.add_argument("seed", type=int)
    replay = sub.add_parser("fit")
    replay.add_argument("trace", type=Path)
    replay.add_argument("policy", type=Path)
    replay.add_argument("ep", type=int)
    replay.add_argument("--ged-report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        if min(args.timed, args.calibration) < 1:
            parser.error("Prompt counts must be positive")
        prepare(args.dataset, args.output, args.timed, args.calibration, args.seed)
    else:
        fit(args.trace, args.policy, args.ep, args.ged_report)


if __name__ == "__main__":
    main()
