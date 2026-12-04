# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""The rich per-trial benchmark log -- the single format every arm emits.

The old log stored only a best-so-far scalar ``optimization_trace`` plus one
``optimal_value``. That threw away everything needed for multi-objective and
constrained problems (multiple outcomes, feasibility, hypervolume) and made true
cumulative regret unrecoverable. This schema instead records, for every trial,
the ``config`` and the full outcome dict -- both the ``observed`` values the
optimizer saw and the noiseless ``oracle`` values used for scoring -- plus
feasibility. Every derived curve (see ``metrics.py``) is computed from this.

All arms write the same ``RunLog``:
- baselines pull per-trial ``observed`` from the Ax experiment and ``oracle`` by
  re-evaluating (``get_oracle_experiment_from_params``);
- SARA's oracle already returns the noiseless value, so its reported metrics land
  in ``oracle`` (and, absent a noisy arm, ``observed`` mirrors it).

Stdlib-only on purpose: the scorer and plotter depend on this without pulling in
torch/Ax. The optimum lives here (for scoring) and never reaches an optimizer.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lenz_bench.paths import results_dir

# The four objective/constraint structures a problem can have.
STRUCTURES: tuple[str, ...] = ("soo", "constrained_soo", "moo", "constrained_moo")


@dataclass(frozen=True)
class Trial:
    """One evaluation: the config, the outcomes it produced, and feasibility.

    ``observed`` and ``oracle`` are keyed by outcome name (objectives and
    constraints alike). With no noise they are equal; a noisy arm makes
    ``observed`` the value the optimizer saw and ``oracle`` the ground truth.
    """

    i: int
    config: dict[str, float]
    observed: dict[str, float]
    oracle: dict[str, float]
    feasible: bool


@dataclass(frozen=True)
class Optimum:
    """Scoring anchors. ``value`` for single-objective (the best objective
    value); ``max_hv`` for multi-objective (the maximum hypervolume); and
    ``worst_feasible`` for constrained problems (the value substituted for
    infeasible trials). Any may be ``None`` when unknown."""

    value: float | None = None
    max_hv: float | None = None
    worst_feasible: float | None = None


@dataclass(frozen=True)
class RunLog:
    """A full (problem, method, seed) run: metadata + every trial's raw data."""

    problem: str
    method: str
    seed: int
    structure: str  # one of STRUCTURES
    dim: int
    num_trials: int
    objectives: dict[str, str]  # outcome name -> "min" | "max"
    constraints: list[str]  # constraint outcome names; feasible = slack >= 0
    ref_point: list[float] | None  # multi-objective only, aligned to objectives order
    optimum: Optimum
    trials: list[Trial] = field(default_factory=list)
    model: str | None = None  # the SARA arm's model tag; None for baselines
    n_init: int | None = None  # Sobol init points before the model, if any
    # SARA prompt-variant provenance (None for baselines): the variant tag and a
    # content hash of the (SYSTEM.md, LENZ_REFERENCE.md) pair that produced this run.
    variant: str | None = None
    prompt_hash: str | None = None
    # The pi thinking/effort level the SARA agent ran at (None for baselines).
    thinking: str | None = None
    # Optional task-level hint and sandbox reference treatment provenance.
    task_hint: str | None = None
    # Optional sandbox reference treatment and exact staged-file checksums.
    reference_bundle: str | None = None
    reference_hashes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunLog:
        return cls(
            problem=data["problem"],
            method=data["method"],
            seed=data["seed"],
            structure=data["structure"],
            dim=data["dim"],
            num_trials=data["num_trials"],
            objectives=dict(data["objectives"]),
            constraints=list(data["constraints"]),
            ref_point=(
                list(data["ref_point"]) if data.get("ref_point") is not None else None
            ),
            optimum=Optimum(**data["optimum"]),
            trials=[Trial(**t) for t in data.get("trials", [])],
            model=data.get("model"),
            n_init=data.get("n_init"),
            variant=data.get("variant"),
            prompt_hash=data.get("prompt_hash"),
            thinking=data.get("thinking"),
            task_hint=data.get("task_hint"),
            reference_bundle=data.get("reference_bundle"),
            reference_hashes=dict(data.get("reference_hashes", {})),
        )


def _stem(problem: str, method: str, seed: int, model: str | None) -> str:
    """Canonical filename stem. The model tag is included only when present so
    baseline and SARA logs never collide."""
    parts = [problem, method]
    if model is not None:
        parts.append(model.replace("/", "-").replace(":", "-"))
    parts.append(f"seed{seed}")
    return "__".join(parts)


def log_path(
    problem: str,
    method: str,
    seed: int,
    model: str | None = None,
    directory: Path | None = None,
) -> Path:
    """Canonical path for one run's log, under ``directory`` (default: legacy flat
    ``results/``). Callers pass ``baselines_dir()`` or ``variant_dir(tag)``."""
    directory = directory or results_dir()
    return directory / f"{_stem(problem, method, seed, model)}.json"


def write_log(log: RunLog, directory: Path | None = None) -> Path:
    """Serialize a ``RunLog`` to its canonical path under ``directory`` and
    return it (creating the directory if needed)."""
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    path = log_path(log.problem, log.method, log.seed, log.model, directory)
    path.write_text(json.dumps(log.to_dict(), indent=2) + "\n")
    return path


def read_log(path: Path) -> RunLog:
    """Load one ``RunLog`` from disk."""
    return RunLog.from_dict(json.loads(path.read_text()))


def load_logs(problem: str, directory: Path | None = None) -> dict[str, list[RunLog]]:
    """All logs for a problem, grouped by method name."""
    directory = directory or results_dir()
    by_method: dict[str, list[RunLog]] = {}
    for path in sorted(directory.glob(f"{problem}__*.json")):
        log = read_log(path)
        by_method.setdefault(log.method, []).append(log)
    return by_method
