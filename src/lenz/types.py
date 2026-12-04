# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Core value types for lenz — search-space parameters, trials, config, and the
result objects the API hands back."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from lenz.acquisition_contract import default_acqf, validate_acqf


@dataclass(frozen=True)
class Range:
    """A numeric parameter on ``[lower, upper]``. ``type`` is ``"float"`` or
    ``"int"``; ``step`` discretizes it; ``log_scale`` searches in log space."""

    lower: float
    upper: float
    step: float | None = None
    type: str = "float"
    log_scale: bool = False

    @property
    def param_type(self) -> str:
        """The parameter type string (``"float"`` / ``"int"``)."""
        return self.type


@dataclass(frozen=True)
class Choice:
    """A categorical parameter. ``ordered=False`` (default) is an unordered choice
    (CategoricalKernel); ``ordered=True`` is treated as an ordinal integer."""

    values: list[Any]
    ordered: bool = False


Config = dict[str, Any]
Metrics = dict[str, float]
Bounds = dict[str, list]
Radii = dict[str, float | list]
KernelExpression = dict[str, Any]


@dataclass(frozen=True)
class KernelPolicy:
    """Default kernel expression plus optional outcome-specific overrides.

    Expressions are JSON-shaped dictionaries compiled and validated against the
    search space by ``lenz.core.kernel``. An outcome absent from
    ``by_outcome`` inherits ``default``; a missing default preserves BoTorch's
    model defaults.
    """

    default: KernelExpression | None = None
    by_outcome: dict[str, KernelExpression] = field(default_factory=dict)

    def __post_init__(self) -> None:
        invalid = [name for name in self.by_outcome if not name]
        if invalid:
            raise ValueError("kernel outcome names must be non-empty strings")


@dataclass(frozen=True)
class OutcomeObservation:
    """One model-only observation for a single outcome, in original units."""

    config: Config
    value: float
    source: str | None = None


@dataclass(frozen=True)
class OutcomeDataset:
    """Model-only observations for one metric, keyed by metric on the Frame."""

    observations: list[OutcomeObservation]
    source: str | None = None


@dataclass(frozen=True)
class Objective:
    """One objective in a (possibly multi-objective) frame: a metric name and a
    direction. ``minimize=False`` (default) maximizes. A frame with two or more
    objectives runs multi-objective BO (hypervolume improvement)."""

    metric: str
    minimize: bool = False


@dataclass(frozen=True)
class Constraint:
    """An outcome constraint on a (modeled) metric: feasible iff
    ``lower <= metric <= upper``. Original units. At least one bound required."""

    metric: str
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        if self.lower is None and self.upper is None:
            raise ValueError(f"constraint on '{self.metric}' needs a lower or upper")
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            raise ValueError(
                f"constraint on '{self.metric}': lower {self.lower} > "
                f"upper {self.upper}"
            )

    def satisfied(self, value: float) -> bool:
        """Whether ``value`` is feasible under this constraint."""
        if self.lower is not None and value < self.lower:
            return False
        if self.upper is not None and value > self.upper:
            return False
        return True


# Trial lifecycle. A point enters the frame only via ``submit``: SUBMITTED feeds
# X_pending into the acqf (an in-flight evaluation); ``observe`` resolves it to
# OBSERVED (which builds the Y matrix); WITHDRAWN and ordinary failures are
# excluded from the GP fit. Configuration-dependent crashes may condition the
# fitted objective GP through derived virtual observations.
SUBMITTED = "submitted"
OBSERVED = "observed"
FAILED = "failed"
WITHDRAWN = "withdrawn"

FAILURE_KIND_CRASH = "crash"
FAILURE_KIND_OTHER = "other"
FAILURE_KINDS = (FAILURE_KIND_CRASH, FAILURE_KIND_OTHER)


@dataclass(frozen=True)
class Suggestion:
    """A candidate returned by ``suggest``: the config to try, its acquisition
    value(s), and the acqf used. ``trial_id`` is always None — ``suggest`` records
    nothing; commit a config with ``submit`` and resolve it with ``observe``,
    ``fail``, or ``withdraw``."""

    config: Config
    acquisition_values: dict[str, float]
    trial_id: str | None = None
    acqf: str | None = None


@dataclass(frozen=True)
class Prediction:
    """Posterior mean/variance per metric at a queried config (original units).

    ``prob_feasible`` is P(all outcome constraints hold) at the config, in
    ``[0, 1]`` — set only when the frame has constraints, else ``None``."""

    mean: Metrics
    variance: Metrics
    prob_feasible: float | None = None
    acquisition_values: dict[str, float] = field(default_factory=dict)


@dataclass
class Trial:
    """A raw log row in ORIGINAL units. Source of truth — everything derived
    (encoding, Y matrix, fitted model) is recomputed from these per fit."""

    trial_id: str
    config: Config
    status: str = SUBMITTED
    metrics: Metrics = field(default_factory=dict)
    failure_kind: str | None = None
    suggested: bool = False  # did lenz suggest this config
    acqf: str | None = None  # acqf used to suggest it, if any


@dataclass
class Shelf:
    """The Frame's current (mutable) config — the agent edits this on the fly.

    ``objectives`` is the single source of truth for what the frame optimizes:
    one entry is single-objective BO, two or more is multi-objective (hypervolume
    improvement). It is never empty — an unspecified Shelf defaults to one
    objective named ``"objective"``. The scalar ``objective`` / ``minimize``
    accessors are a read-only view of the primary (first) objective.
    """

    acqf: str = "__automatic__"
    acqf_params: dict[str, float] = field(default_factory=dict)
    bounds: dict[str, list[float]] = field(default_factory=dict)  # per-name overrides
    constraints: list[Constraint] = field(default_factory=list)  # outcome constraints
    objectives: list[Objective] = field(default_factory=list)  # >= 1; [0] is primary
    tracked_metrics: list[str] = field(default_factory=list)  # modeled, not optimized
    kernel: KernelPolicy | None = None
    reference_point: dict[str, float] | None = None  # MOO, original metric units
    n_init: int | None = None  # Sobol warm-up size before the model; None → space.dim
    sobol_seed: int = 42  # Sobol scramble seed (fixed; overridable, not agent-facing)

    def __post_init__(self) -> None:
        if not self.objectives:
            self.objectives = [Objective("objective", False)]
        if self.acqf == "__automatic__":
            self.acqf = default_acqf(is_moo=self.is_moo)
        self.acqf = self.acqf.lower()
        validate_acqf(
            self.acqf,
            is_moo=self.is_moo,
            has_constraints=bool(self.constraints),
        )
        invalid_tracked = [
            metric
            for metric in self.tracked_metrics
            if not isinstance(metric, str) or not metric
        ]
        if invalid_tracked:
            raise ValueError("tracked metric names must be non-empty strings")
        if len(set(self.tracked_metrics)) != len(self.tracked_metrics):
            raise ValueError("tracked metric names must be unique")
        self.validate_reference_point()

    def validate_reference_point(self) -> None:
        """Validate an explicit MOO reference point against the objectives."""
        if self.reference_point is None:
            return
        if not isinstance(self.reference_point, dict):
            raise ValueError(
                "reference_point must be a JSON object keyed by objective metric"
            )
        if not self.is_moo:
            raise ValueError(
                "reference_point is only meaningful for multi-objective optimization; "
                "remove it for a single-objective study"
            )
        expected = {o.metric for o in self.objectives}
        actual = set(self.reference_point)
        if actual != expected:
            raise ValueError(
                "reference_point must contain exactly the objective metrics "
                f"{sorted(expected)}; got {sorted(actual)}"
            )
        invalid_values = [
            name
            for name, value in self.reference_point.items()
            if isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ]
        if invalid_values:
            raise ValueError(
                "reference_point values must be finite numbers; invalid metrics: "
                f"{invalid_values}"
            )

    @property
    def objective(self) -> str:
        """The primary objective's metric name (single-objective view)."""
        return self.objectives[0].metric

    @property
    def minimize(self) -> bool:
        """The primary objective's direction (single-objective view)."""
        return self.objectives[0].minimize

    def objective_specs(self) -> list[Objective]:
        """The objective list (always non-empty); ``[0]`` is the primary."""
        return list(self.objectives)

    @property
    def is_moo(self) -> bool:
        """True when there are two or more objectives (multi-objective mode)."""
        return len(self.objectives) > 1


@dataclass
class Event:
    """A logged config mutation — the agent's loop-editing trajectory."""

    kind: str
    detail: dict[str, Any]
    after_trials: int


@dataclass
class Diagnostics:
    """Legacy rich-diagnostics container (kept for compatibility). The live model
    report is ``Frame.diagnostics()`` → a plain dict (see ``core/diagnostics.py``)."""

    experiment_summary: dict[str, Any]
    kernel_hyperparameters: dict[str, Any]
    sobol_indices: dict[str, Any]
    cross_validation: dict[str, Any]
    pareto_front: dict[str, Any]
    categorical_coverage: dict[str, Any]
    exploration_signals: dict[str, Any]
    narrative: str
