# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""LCBench search space + the two SARA-arm parameter encodings.

The 7-parameter LCBench search space, mirrored verbatim from
``ax/benchmark/problems/surrogate/lcbench/utils.py::get_lcbench_search_space`` so
both arms optimize the identical surrogate the Ax baseline does. Two encodings:

- **no-prior arm** -- SARA sees a neutral unit cube ``x0..x6`` and a metric ``y``;
  ``unit_to_native`` maps the cube to native LCBench values with the correct
  per-parameter log/int scaling, so the search *geometry* matches the with-prior
  arm exactly. Only the labels are hidden.
- **with-prior arm** -- SARA sees the real parameter names/ranges/scales (from
  ``priors/lcbench.md``) and configures lenz herself; ``prepare_native`` just
  rounds the integer parameters and clamps to bounds before the surrogate call.

The cold reference eval (``evaluate``) and known optimum (``optimal_value``) need
Ax + the cached learning-curve data, so they import Ax lazily -- the pure mapping
above stays torch/Ax-free and cheap to import. Production oracle evaluation retains
the fitted Ax problem in ``LCBenchProblem``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Budget for the SARA LCBench arms; matches problems.py's lcbench num_trials.
BUDGET: int = 80


@dataclass(frozen=True)
class LCBenchParam:
    """One LCBench hyperparameter: native bounds plus its scale/type flags."""

    name: str
    lower: float
    upper: float
    log: bool
    is_int: bool


# Column order matches get_lcbench_search_space() -- the no-prior cube maps x{i}
# to the i-th entry, so this order is load-bearing.
LCBENCH_PARAMS: list[LCBenchParam] = [
    LCBenchParam("batch_size", 16, 512, log=True, is_int=True),
    LCBenchParam("max_dropout", 0.0, 1.0, log=False, is_int=False),
    LCBenchParam("max_units", 64, 1024, log=True, is_int=True),
    LCBenchParam("num_layers", 1, 4, log=False, is_int=True),
    LCBenchParam("learning_rate", 1e-4, 1e-1, log=True, is_int=False),
    LCBenchParam("momentum", 0.1, 0.99, log=True, is_int=False),
    LCBenchParam("weight_decay", 1e-5, 1e-1, log=False, is_int=False),
]

DIM: int = len(LCBENCH_PARAMS)
DATASET_METRIC: str = "Train/val_accuracy"


def accuracy_runtime_pareto_indices(
    accuracies: Sequence[float], runtimes: Sequence[float]
) -> list[int]:
    """Return non-dominated indices for maximizing accuracy and minimizing runtime."""
    if len(accuracies) != len(runtimes):
        raise ValueError("accuracies and runtimes must have the same length")

    order = sorted(
        range(len(accuracies)),
        key=lambda index: (runtimes[index], -accuracies[index]),
    )
    indices: list[int] = []
    best_accuracy = float("-inf")
    for index in order:
        if accuracies[index] > best_accuracy:
            indices.append(index)
            best_accuracy = accuracies[index]
    return indices


def _coerce(param: LCBenchParam, native: float) -> float | int:
    """Round integer parameters and clamp any value to the native bounds."""
    if param.is_int:
        return max(int(param.lower), min(int(param.upper), int(round(native))))
    return max(param.lower, min(param.upper, float(native)))


def unit_to_native(unit: Mapping[str, float]) -> dict[str, float | int]:
    """Map a unit-cube config ``{"x0":u, ...}`` to native LCBench values.

    Each ``x{i}`` (clamped to [0, 1]) is mapped through the i-th parameter's scale:
    geometric for log dims, linear otherwise, then int-rounded where required. The
    log mapping makes the cube coordinate the *log* coordinate, so a GP over the
    cube sees the same geometry as the with-prior arm's log-scaled space.
    """
    native: dict[str, float | int] = {}
    for i, param in enumerate(LCBENCH_PARAMS):
        u = min(1.0, max(0.0, float(unit[f"x{i}"])))
        if param.log:
            value = param.lower * (param.upper / param.lower) ** u
        else:
            value = param.lower + u * (param.upper - param.lower)
        native[param.name] = _coerce(param, value)
    return native


def prepare_native(config: Mapping[str, float]) -> dict[str, float | int]:
    """Sanitize a real-named native config (with-prior arm) for the surrogate:
    round integer parameters, clamp every value to its native bounds."""
    return {p.name: _coerce(p, float(config[p.name])) for p in LCBENCH_PARAMS}


def space_spec() -> dict[str, dict[str, object]]:
    """The lenz ``--space`` spec for the with-prior arm -- real names, native
    bounds, and the exact log/int flags of the LCBench search space."""
    return {
        p.name: {
            "kind": "range",
            "lower": p.lower,
            "upper": p.upper,
            "log_scale": p.log,
            "type": "int" if p.is_int else "float",
        }
        for p in LCBENCH_PARAMS
    }


def optimal_value(dataset: str) -> float | None:
    """The known best validation accuracy for ``dataset`` (for scoring/plots), or
    None if unknown. Reads Ax's static table -- no surrogate fit needed."""
    # Lazy: keep the pure mapping above free of the heavy Ax import.
    from ax.benchmark.problems.surrogate.lcbench.early_stopping import OPTIMAL_VALUES

    return OPTIMAL_VALUES.get(dataset)


def evaluate(dataset: str, native: Mapping[str, float | int]) -> float:
    """Evaluate one native config against the LCBench surrogate -> final-epoch
    validation accuracy (the last column of the predicted learning curve).

    Builds the surrogate problem (fits a deterministic RandomForest from the
    cached learning-curve data) on each call. This remains the cold reference path;
    the production oracle evaluates a retained ``LCBenchProblem`` instead.
    """
    # Lazy: Ax + the cached data are only needed at eval time, inside the oracle.
    from ax.benchmark.problems.surrogate.lcbench.early_stopping import (
        get_lcbench_early_stopping_benchmark_problem,
    )

    # Importing the problem module installs the declared-feature-order fit.
    import lenz_bench.problems.lcbench.problem  # noqa: F401

    problem = get_lcbench_early_stopping_benchmark_problem(
        dataset_name=dataset, num_trials=BUDGET
    )
    curve = problem.test_function.evaluate_true(dict(native))  # shape (1, n_epochs)
    return float(curve[0, -1])
