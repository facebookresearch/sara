# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Derive metric curves from a ``RunLog``.

Everything here is computed post-hoc from the raw per-trial outcomes recorded in
``runlog.py`` -- the same inputs for every arm, so comparisons are apples-to-
apples. By default we score the noiseless ``oracle`` values (ground truth);
``source="observed"`` scores what the optimizer actually saw.

Single-objective metrics are stdlib-only. The multi-objective hypervolume path
lazily imports botorch (reusing its Pareto/HV utilities), so importers that only
touch the single-objective curves -- the plotter, typically -- never pull torch.

Constrained problems gate on feasibility: an infeasible trial's objective is
replaced by ``optimum.worst_feasible`` (as Ax does), so it can never improve the
best-so-far and its instantaneous regret is the worst-feasible regret.
"""

from __future__ import annotations

from dataclasses import dataclass

from lenz_bench.runlog import RunLog

_MINIMIZE = "min"


@dataclass(frozen=True)
class Aggregate:
    """Per-evaluation median curve with a 10th-90th percentile band across seeds."""

    evaluations: list[int]
    center: list[float]
    lower: list[float]
    upper: list[float]
    n_seeds: int


def _sole_objective(log: RunLog) -> tuple[str, str]:
    """The single objective's ``(name, direction)`` -- single-objective only."""
    if len(log.objectives) != 1:
        raise ValueError(
            f"{log.problem}: single-objective metric on a {log.structure} run "
            f"with objectives {list(log.objectives)}"
        )
    ((name, direction),) = log.objectives.items()
    return name, direction


def _outcomes(log: RunLog, source: str) -> str:
    if source not in ("oracle", "observed"):
        raise ValueError(f"source must be 'oracle' or 'observed', got {source!r}")
    return source


def per_trial_objective(log: RunLog, source: str = "oracle") -> list[float]:
    """The objective value per trial, with infeasible trials substituted by
    ``worst_feasible`` (constrained problems only)."""
    name, _ = _sole_objective(log)
    src = _outcomes(log, source)
    worst = log.optimum.worst_feasible
    values: list[float] = []
    for t in log.trials:
        raw = float((t.oracle if src == "oracle" else t.observed)[name])
        if log.constraints and not t.feasible and worst is not None:
            raw = worst
        values.append(raw)
    return values


def best_value(log: RunLog, source: str = "oracle") -> list[float]:
    """Best-so-far objective value (feasible), running min/max per direction."""
    _, direction = _sole_objective(log)
    values = per_trial_objective(log, source)
    out: list[float] = []
    current: float | None = None
    for v in values:
        if current is None:
            current = v
        else:
            current = min(current, v) if direction == _MINIMIZE else max(current, v)
        out.append(current)
    return out


def _regret(value: float, direction: str, optimum: float) -> float:
    """Non-negative distance to the optimum, oriented by direction."""
    return value - optimum if direction == _MINIMIZE else optimum - value


def simple_regret(log: RunLog, source: str = "oracle") -> list[float]:
    """Best-so-far simple regret: distance from the best value to the optimum."""
    _, direction = _sole_objective(log)
    optimum = _require_value(log)
    return [_regret(v, direction, optimum) for v in best_value(log, source)]


def instantaneous_regret(log: RunLog, source: str = "oracle") -> list[float]:
    """Per-trial regret of the point evaluated at that trial (not best-so-far).

    Recoverable only because the raw per-trial value is recorded -- the old
    best-so-far-only log could not produce this."""
    _, direction = _sole_objective(log)
    optimum = _require_value(log)
    return [_regret(v, direction, optimum) for v in per_trial_objective(log, source)]


def cumulative_regret(log: RunLog, source: str = "oracle") -> list[float]:
    """Textbook cumulative regret: running sum of instantaneous regret."""
    total = 0.0
    out: list[float] = []
    for r in instantaneous_regret(log, source):
        total += r
        out.append(total)
    return out


def feasibility_trace(log: RunLog) -> list[bool]:
    """Per-trial feasibility."""
    return [t.feasible for t in log.trials]


def hypervolume_trace(log: RunLog, source: str = "oracle") -> list[float]:
    """Cumulative dominated hypervolume of the feasible points vs the reference
    point -- the multi-objective analogue of best-so-far value.

    Every objective is converted to maximization (negating ``min`` objectives and
    the matching reference-point coords). Two objectives use an exact, stdlib-only
    computation (keeping the scorer/plotter torch-free); 3+ objectives fall back to
    botorch, imported lazily."""
    if log.ref_point is None:
        raise ValueError(f"{log.problem}: hypervolume needs a ref_point")
    names = list(log.objectives)
    directions = [log.objectives[n] for n in names]
    src = _outcomes(log, source)

    def to_max(vec: list[float]) -> list[float]:
        return [(-v if d == _MINIMIZE else v) for v, d in zip(vec, directions)]

    ref = to_max(log.ref_point)
    accumulated: list[list[float]] = []
    out: list[float] = []
    for t in log.trials:
        if (not log.constraints) or t.feasible:
            outcomes = t.oracle if src == "oracle" else t.observed
            accumulated.append(to_max([float(outcomes[n]) for n in names]))
        out.append(_hypervolume(accumulated, ref))
    return out


def _hypervolume(points: list[list[float]], ref: list[float]) -> float:
    """Hypervolume dominated by ``points`` over reference ``ref`` (maximization)."""
    if not points:
        return 0.0
    if len(ref) == 2:
        return _hypervolume_2d(points, ref)
    return _hypervolume_nd(points, ref)


def _hypervolume_2d(points: list[list[float]], ref: list[float]) -> float:
    """Exact 2-objective hypervolume (maximization), stdlib-only. Sum the
    staircase strips of the Pareto front above the reference point."""
    dominating = [p for p in points if p[0] > ref[0] and p[1] > ref[1]]
    if not dominating:
        return 0.0
    # Pareto front: sort by obj0 descending, keep points with strictly greater obj1.
    dominating.sort(key=lambda p: (-p[0], -p[1]))
    pareto: list[list[float]] = []
    best_obj1 = float("-inf")
    for p in dominating:
        if p[1] > best_obj1:
            pareto.append(p)
            best_obj1 = p[1]
    area = 0.0
    for i, p in enumerate(pareto):
        next_obj0 = pareto[i + 1][0] if i + 1 < len(pareto) else ref[0]
        area += (p[0] - next_obj0) * (p[1] - ref[1])
    return area


def _hypervolume_nd(points: list[list[float]], ref: list[float]) -> float:
    """3+ objective hypervolume via botorch (lazy import)."""
    import torch
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    from botorch.utils.multi_objective.pareto import is_non_dominated

    y = torch.tensor(points, dtype=torch.double)
    pareto = y[is_non_dominated(y)]
    hv = Hypervolume(ref_point=torch.tensor(ref, dtype=torch.double))
    return float(hv.compute(pareto))


def _require_value(log: RunLog) -> float:
    if log.optimum.value is None:
        raise ValueError(f"{log.problem}: regret needs optimum.value")
    return log.optimum.value


_CURVES = {
    "simple_regret": simple_regret,
    "instantaneous_regret": instantaneous_regret,
    "cumulative_regret": cumulative_regret,
    "best_value": best_value,
    "hypervolume": hypervolume_trace,
}


def curve(log: RunLog, metric: str, source: str = "oracle") -> list[float]:
    """Dispatch to the named metric curve."""
    if metric not in _CURVES:
        raise KeyError(f"unknown metric '{metric}'; have {sorted(_CURVES)}")
    return _CURVES[metric](log, source)


def _percentile(sorted_xs: list[float], p: float) -> float:
    """Linear-interpolated percentile (matches numpy's default), stdlib-only."""
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    k = (len(sorted_xs) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo)


def aggregate(
    logs: list[RunLog], metric: str = "simple_regret", source: str = "oracle"
) -> Aggregate:
    """Median curve with a 10th-90th percentile band over seeds, spanning the full
    budget.

    An agent that stops early (declares convergence before the budget) leaves a
    short curve. Rather than truncate every seed to the shortest one -- which
    silently cut the comparison off at the first early-stopping seed -- we carry
    each seed's last value forward to the shared budget horizon. For best-so-far
    metrics (``simple_regret``/``best_value``/``hypervolume``) that holds the
    converged value, which is the honest extension of a run that stopped because
    it had nothing left to gain; cumulative regret likewise plateaus at its last
    total. The horizon is the problem budget (``num_trials``), or the longest
    observed curve if a run over-ran it."""
    curves = [curve(log, metric, source) for log in logs if log.trials]
    if not curves:
        return Aggregate([], [], [], [], 0)
    horizon = max(
        max(log.num_trials for log in logs if log.trials),
        max(len(c) for c in curves),
    )
    curves = [c + [c[-1]] * (horizon - len(c)) for c in curves]
    center: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for i in range(horizon):
        column = sorted(c[i] for c in curves)
        center.append(_percentile(column, 50))
        lower.append(_percentile(column, 10))
        upper.append(_percentile(column, 90))
    return Aggregate(list(range(1, horizon + 1)), center, lower, upper, len(curves))
