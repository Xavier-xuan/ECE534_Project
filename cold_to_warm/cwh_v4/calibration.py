"""Fit a fixed CWH policy from disjoint calibration and holdout routing traces."""
from dataclasses import dataclass

import numpy as np

EXPERTS = 128
LAYERS = 48
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


@dataclass
class Batch:
    ids: np.ndarray    # Real rows only; the runtime replay payload can keep padding.
    weights: np.ndarray
    call: int
    payload: object = None


def linear_owners(ep_size):
    if ep_size not in (4, 8, 16):
        raise ValueError("Calibration requires linear EP4, EP8, or EP16")
    return np.arange(EXPERTS) // (EXPERTS // ep_size)


def histogram(ids, weights=None):
    ids = np.asarray(ids).reshape(-1)
    valid = ids >= 0
    return np.bincount(
        ids[valid], weights=None if weights is None else weights.reshape(-1)[valid],
        minlength=EXPERTS,
    )


def measure(groups, owners, route, rule=None, baseline=None):
    peak = kept = 0
    expert_load = np.zeros(EXPERTS, dtype=np.int64)
    for step, sources in enumerate(groups):
        load = np.zeros(EXPERTS, dtype=np.int64)
        for source, batch in enumerate(sources):
            if baseline is not None and (rule is None or not len(batch.ids)):
                load += baseline[step][source]
            else:
                load += histogram(route(batch, rule))
        rank_load = np.bincount(owners, weights=load)
        peak += int(rank_load.max())
        kept += int(load.sum())
        expert_load += load
    return peak, kept, expert_load


def fit_layer(layer, train, holdout, owners, route, *, min_gain=0.02,
              max_cold_mass=0.005, max_extra_calls=0.01, shortlist=6,
              holdout_baseline=None):
    """Shortlist on train only, then replay one winner on held-out requests.

    Gate affinity screens W candidates. The cold mass bound is a quality proxy;
    downstream accuracy still needs the paired QA benchmark.
    """
    result = dict(layer=layer, enabled=False)
    if not train or not holdout:
        raise ValueError(f"Missing a calibration split at layer {layer}")
    train_reference = [[histogram(route(batch, None)) for batch in step] for step in train]
    holdout_reference = [[histogram(route(batch, None)) for batch in step] for step in holdout]
    base = measure(train, owners, route, baseline=train_reference)
    valid_base = measure(holdout, owners, route, baseline=holdout_reference)
    if holdout_baseline is not None:
        peak, kept, experts = valid_base
        rows = sum(len(batch.ids) for step in holdout for batch in step)
        holdout_baseline.update(
            layer=layer, real_rows=rows, kept_assignments=kept,
            kept_per_real_row=kept / rows if rows else None,
            mean_step_max_rank_load=peak / len(holdout),
            assignments_by_rank=np.bincount(owners, weights=experts).astype(int).tolist(),
        )
    if not base[0] or not valid_base[0]:
        return {**result, "reason": "no_routes"}

    fit_batches = [batch for step in train for batch in step if len(batch.ids)]
    fit_ids = np.concatenate([batch.ids for batch in fit_batches])
    fit_weights = np.concatenate([batch.weights for batch in fit_batches])
    mass = histogram(fit_ids, fit_weights)
    cold_order = np.lexsort((np.arange(EXPERTS), mass))
    rank_load = np.bincount(owners, weights=base[2])
    hot_ranks = np.argsort(-rank_load, kind="stable")[:2]
    hot_order = np.argsort(-base[2], kind="stable")
    candidates = []
    for hot in [int(e) for e in hot_order if owners[e] in hot_ranks and base[2][e]][:3]:
        cold_slots = [int(e) for e in cold_order if owners[e] != owners[hot]
                      and 0 < mass[e] <= max_cold_mass * mass.sum()][:4]
        for cold in cold_slots:
            has_cold = (fit_ids == cold).any(axis=1)
            affinity = histogram(fit_ids[has_cold], fit_weights[has_cold])
            warm_choices = [int(e) for e in np.argsort(-affinity, kind="stable")
                            if e not in (cold, hot) and affinity[e] > 0][:2]
            for warm in warm_choices:
                for fraction in FRACTIONS:
                    projected = rank_load.copy()
                    projected[owners[cold]] += fraction * base[2][hot] - base[2][cold]
                    projected[owners[hot]] -= fraction * base[2][hot]
                    projected[owners[warm]] += base[2][cold]
                    candidates.append((float(projected.max()), cold, warm, hot, fraction))

    def acceptable(score, reference):
        return (score[0] <= reference[0] * (1 - min_gain)
                and score[1] <= reference[1] * (1 + max_extra_calls))

    winner = None
    best = None
    for _, cold, warm, hot, fraction in sorted(candidates)[:shortlist]:
        rule = dict(layer=layer, enabled=True, cold=cold, warm=warm,
                    hot=hot, replica_fraction=fraction)
        score = measure(train, owners, route, rule)
        if acceptable(score, base) and (best is None or score[:2] < best[:2]):
            winner, best = rule, score
    if winner is None:
        return {**result, "reason": "train_gate"}
    val_mass = sum(
        histogram(batch.ids, batch.weights)
        for step in holdout for batch in step
    )
    if val_mass[winner["cold"]] > max_cold_mass * val_mass.sum():
        return {**result, "reason": "holdout_cold_mass"}
    valid = measure(holdout, owners, route, winner)
    if not acceptable(valid, valid_base):
        return {**result, "reason": "holdout_gate"}
    return {**winner, "calibration": {
        "train_peak": [base[0], best[0]],
        "holdout_peak": [valid_base[0], valid[0]],
        "holdout_kept": [valid_base[1], valid[1]],
    }}
