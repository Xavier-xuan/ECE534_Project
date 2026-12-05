"""Separate diagnostic forwards for the four consecutive MoE phases."""
from __future__ import annotations

from contextlib import contextmanager
import time

import torch

from .ep_loading import ep_modules


PHASES = ("routing", "dispatch", "expert", "return_combine")


class PhaseTimer:
    """One reusable CUDA event pair per phase per layer, on the calling stream."""

    def __init__(self, device, layers):
        self.device = device
        self.layers = layers
        self.events = {}
        if device.type == "cuda":
            stream = torch.cuda.current_stream(device)
            for label in PHASES:
                pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                         for _ in range(layers)]
                self.events[label] = pairs
                # CUDA initializes events lazily. Do this once outside all measured forwards.
                for start, end in pairs:
                    start.record(stream)
                    end.record(stream)
            stream.synchronize()
        self.reset()

    def reset(self):
        self.calls = dict.fromkeys(PHASES, 0)
        self.cpu_ms = dict.fromkeys(PHASES, 0.0)

    @contextmanager
    def __call__(self, label):
        index = self.calls[label]
        self.calls[label] += 1
        if self.device.type == "cuda":
            start, end = self.events[label][index]
            stream = torch.cuda.current_stream(self.device)
            start.record(stream)
            try:
                yield
            finally:
                end.record(stream)
        else:
            start = time.perf_counter()
            try:
                yield
            finally:
                self.cpu_ms[label] += (time.perf_counter() - start) * 1000

    def totals(self):
        """Called after synchronizing the entire diagnostic forward."""
        if any(n != self.layers for n in self.calls.values()):
            raise RuntimeError(f"Expected {self.layers} calls per phase; saw {self.calls}")
        if self.device.type == "cuda":
            return {p: sum(a.elapsed_time(b) for a, b in self.events[p]) for p in PHASES}
        return self.cpu_ms.copy()


@contextmanager
def instrument_moe(model, device):
    modules = [module for _, module in ep_modules(model)]
    if not modules:
        raise ValueError("Phase profiling requires MoE modules")
    timer = PhaseTimer(device, len(modules))
    previous = [module.phase_timer for module in modules]
    try:
        for module in modules:
            module.phase_timer = timer
        yield timer
    finally:
        for module, old in zip(modules, previous, strict=True):
            module.phase_timer = old


def summarize_profile(samples, device_type):
    """Use the same critical rank and median repeat selection for every stage."""
    groups = len(samples[0])
    repeats = len(samples[0][0])
    ranks = range(len(samples))
    sweep = dict.fromkeys(PHASES, 0.0)
    sweep_wall = 0.0
    critical_ranks = []
    for group in range(groups):
        critical = [max(ranks, key=lambda r: samples[r][group][i]["wall_ms"]) for i in range(repeats)]
        critical_ranks.append(critical)
        rows = [samples[r][group][i] for i, r in enumerate(critical)]
        rows.sort(key=lambda row: row["wall_ms"])
        middle = rows[(repeats - 1) // 2:repeats // 2 + 1]
        for row in middle:
            sweep_wall += row["wall_ms"] / len(middle)
            for p in PHASES:
                sweep[p] += row["stage_ms"][p] / len(middle)
    return {
        "repeats": repeats, "clock": "CUDA current-stream events" if device_type == "cuda" else "CPU wall clock",
        "per_rank_samples": samples, "critical_ranks": critical_ranks,
        "sweep_stage_ms": sweep, "sweep_wall_ms": sweep_wall, "sweep_other_ms": sweep_wall - sum(sweep.values()),
        "aggregation": "For each repeat take all four layer-summed phases from the rank with the slowest "
                       "synchronized instrumented full-forward wall time. Within each batch select the middle "
                       "repeat(s) by that wall time; sum the resulting batch estimates. Other is the wall-time "
                       "residual including attention, other non-MoE work, scoring, and instrumentation overhead. "
                       "CUDA stream intervals include waits and launch gaps, not isolated kernel or wire time. "
                       "Only the separate uninstrumented timing field is used to report throughput.",
    }
