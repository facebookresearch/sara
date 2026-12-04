# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""The ``Problem`` abstraction -- a thin wrapper over Ax's benchmark machinery.

Ax's ``BenchmarkProblem`` is the source of truth: a ``Problem`` mostly holds a
neutral key, a trial budget, and the encodings it supports, and delegates the
actual construction to Ax. Its objective/constraint *structure* (single vs multi
objective, constrained or not) and its scoring anchors (optimum, reference point,
worst-feasible value) are read back OFF the built ``BenchmarkProblem`` rather
than restated -- so there is one source of truth and nothing to keep in sync.

Every problem serves two consumers:
- the baseline arms, via ``ax_problem(encoding)`` -> ``BenchmarkProblem``;
- the agent arm's oracle, via ``evaluate(config, encoding)`` -> the full outcome
  dict (objectives and, later, constraints), computed cheaply without Ax.

``BoTorchProblem`` covers everything backed by a BoTorch ``BaseTestProblem``
(built-in or custom): it auto-classifies the structure from the BoTorch problem's
``num_objectives``/``num_constraints``/``ref_point``. Surrogate problems (LCBench)
get their own ``Problem`` subclass.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

from ax.benchmark.benchmark_problem import (
    BenchmarkProblem,
    get_moo_opt_config,
    get_soo_opt_config,
)
from ax.benchmark.benchmark_test_functions.botorch_test import BoTorchTestFunction
from ax.benchmark.noise import GaussianNoise
from ax.benchmark.problems.synthetic.from_botorch import create_problem_from_botorch
from ax.core.optimization_config import MultiObjectiveOptimizationConfig
from ax.core.parameter import ParameterType, RangeParameter
from ax.core.search_space import SearchSpace
from botorch.test_functions.base import BaseTestProblem
from lenz_bench.encoding import Encoding, linear_unit_to_native
from lenz_bench.runlog import Optimum

# The neutral metric name for the unit-cube encoding's single objective.
_UNIT_OBJECTIVE = "y"


@dataclass(frozen=True)
class ProblemMeta:
    """The objective/constraint structure and scoring anchors of a problem,
    all derived from the built Ax ``BenchmarkProblem``."""

    structure: str  # one of runlog.STRUCTURES
    dim: int
    objectives: dict[str, str]  # outcome name -> "min" | "max"
    constraints: list[str]  # constraint outcome names; feasible = slack >= 0
    ref_point: list[float] | None  # multi-objective only, aligned to objectives
    optimum: Optimum
    outcome_names: list[str]


@dataclass(frozen=True)
class AgentParam:
    """One tunable parameter as presented to the SARA agent (real name + range)."""

    name: str
    lower: float
    upper: float
    log_scale: bool = False
    integer: bool = False


@dataclass(frozen=True)
class AgentSpec:
    """Everything the SARA arm needs to pose a problem to lenz with real names:
    the search space, objectives (name -> "min"/"max"), constraint outcome names
    (feasible = value >= 0, i.e. a slack), and an optional prior text (written to
    ``./prior.md`` in the sandbox). Objective/constraint names here MUST match the
    keys the oracle's ``evaluate`` returns under the same encoding."""

    params: list[AgentParam]
    objectives: dict[str, str]
    constraints: list[str]
    prior: str | None


class Problem(ABC):
    """A benchmark problem: an Ax problem for baselines plus a light oracle."""

    key: str
    num_trials: int
    encodings: tuple[Encoding, ...]

    @abstractmethod
    def ax_problem(
        self, encoding: Encoding = Encoding.NATIVE, seed: int | None = None
    ) -> BenchmarkProblem:
        """The Ax ``BenchmarkProblem`` under the given encoding (for baselines).

        ``seed`` is for seeded problems whose function depends on the replication
        seed (e.g. a per-seed random shift); most problems ignore it."""

    @abstractmethod
    def evaluate(
        self,
        config: Mapping[str, float],
        encoding: Encoding,
        seed: int | None = None,
        noise_fraction: float = 0.0,
    ) -> dict[str, float]:
        """Evaluate one config and return every outcome (the oracle path).

        ``seed`` is passed through for seeded problems; most ignore it.
        ``noise_fraction`` > 0 adds homoscedastic observation noise (0 = noiseless)."""

    @abstractmethod
    def meta(self, encoding: Encoding = Encoding.NATIVE) -> ProblemMeta:
        """Structure + scoring anchors, read off the Ax problem for ``encoding``.

        The encoding matters because outcome *names* differ (native keeps the
        real metric name; unit uses a neutral one), and the RunLog's objective
        keys must match the recorded outcome keys."""

    @abstractmethod
    def agent_spec(self, encoding: Encoding) -> AgentSpec:
        """The search space, objectives, constraints, and prior shown to the SARA
        agent under ``encoding`` (real names for NATIVE, neutral for UNIT)."""


class BoTorchProblem(Problem):
    """A ``Problem`` backed by a BoTorch ``BaseTestProblem``.

    ``test_problem_class`` is either a class or a string resolved from
    ``botorch.test_functions.synthetic`` (multi-objective/constrained classes
    living elsewhere must be passed as classes). ``lower_is_better`` sets the
    objective direction; ``baseline_value`` feeds only Ax's own score (which we
    ignore -- we score from the optimum), and if ``None`` Ax looks it up.
    """

    def __init__(
        self,
        *,
        key: str,
        num_trials: int,
        test_problem_class: type[BaseTestProblem] | str,
        test_problem_kwargs: Mapping[str, object] | None = None,
        lower_is_better: bool = True,
        baseline_value: float | None = None,
        encodings: tuple[Encoding, ...] = (Encoding.NATIVE,),
        context: str | None = None,
        param_specs: list[AgentParam] | None = None,
        objective_names: list[str] | None = None,
        constraint_names: list[str] | None = None,
    ) -> None:
        self.key = key
        self.num_trials = num_trials
        self.test_problem_class = test_problem_class
        self.test_problem_kwargs: dict[str, object] = dict(test_problem_kwargs or {})
        self.lower_is_better = lower_is_better
        self.baseline_value = baseline_value
        self.encodings = encodings
        # Plain-language prior shown only to the with-context (prior) SARA arm --
        # e.g. the named-reaction chemistry hints; baselines never see it.
        self.context = context
        # Real (semantic) parameter specs + outcome names for the prior arm. When
        # absent, the native arm falls back to generic ``x{i}`` / ``objective`` /
        # ``c{i}`` names with the BoTorch bounds.
        self.param_specs = param_specs
        self.objective_names = objective_names
        self.constraint_names = constraint_names

    def ax_problem(
        self, encoding: Encoding = Encoding.NATIVE, seed: int | None = None
    ) -> BenchmarkProblem:
        if encoding is Encoding.NATIVE:
            return self._native_problem
        if encoding is Encoding.UNIT:
            return self._unit_problem()
        raise ValueError(f"{self.key}: unsupported encoding {encoding}")

    def evaluate(
        self,
        config: Mapping[str, float],
        encoding: Encoding = Encoding.UNIT,
        seed: int | None = None,
        noise_fraction: float = 0.0,
    ) -> dict[str, float]:
        """Return every outcome (objectives, then constraint slacks) for one config.

        UNIT: config is ``x0..xd`` in [0, 1], mapped to native via the bounds and
        reported under neutral names. NATIVE: config uses the real parameter names,
        clamped to bounds and reported under the real outcome names.

        ``noise_fraction`` > 0 adds homoscedastic Gaussian observation noise to every
        outcome: ``eps ~ N(0, (noise_fraction * std_domain(outcome))**2)``,
        deterministic in ``(seed, config)`` so re-evaluating the same point returns the
        same value. The scoring path re-evaluates with ``noise_fraction=0`` (the true
        value), so regret is always measured on the noiseless function."""
        import torch

        fn = self._botorch
        dim = fn.dim
        lower, upper = fn.bounds[0].tolist(), fn.bounds[1].tolist()
        if encoding is Encoding.UNIT:
            unit = [float(config[f"x{i}"]) for i in range(dim)]
            native = linear_unit_to_native(unit, lower, upper)
        else:
            names = self._param_names(dim)
            native = [
                min(upper[i], max(lower[i], float(config[names[i]])))
                for i in range(dim)
            ]
        x = torch.tensor(native, dtype=torch.double).unsqueeze(0)  # (1, dim)
        out = self._outcomes(fn, x, encoding)
        if noise_fraction > 0.0:
            out = self._add_noise(out, encoding, noise_fraction, seed, config)
        return out

    def _add_noise(
        self,
        out: dict[str, float],
        encoding: Encoding,
        fraction: float,
        seed: int | None,
        config: Mapping[str, float],
    ) -> dict[str, float]:
        """Add homoscedastic Gaussian noise to each outcome, scaled by ``fraction`` x
        the outcome's spread over the domain. Deterministic in ``(seed, config)`` so a
        repeated evaluation of the same point is reproducible within a run."""
        import hashlib

        import torch

        stds = self._noise_std_base
        if not stds or stds[0] <= 0.0:
            return out
        sigma = fraction * stds[0]  # single homoscedastic scale (objective spread)
        key = f"{seed}|" + "|".join(f"{k}={config[k]}" for k in sorted(config))
        h = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
        gen = torch.Generator().manual_seed(h % (2**63 - 1))
        noisy = dict(out)
        for name in noisy:
            noisy[name] = (
                noisy[name] + float(torch.randn(1, generator=gen).item()) * sigma
            )
        return noisy

    @cached_property
    def _noise_std_base(self) -> list[float]:
        """Per-outcome std of the (noiseless) function over the domain, ordered
        objectives-then-constraints — the base scale for observation noise. Estimated
        once from a fixed 1024-point Sobol sample (deterministic across calls)."""
        import torch
        from torch.quasirandom import SobolEngine

        fn = self._botorch
        dim = fn.dim
        lo, hi = fn.bounds[0], fn.bounds[1]
        unit = SobolEngine(dimension=dim, scramble=True, seed=0).draw(
            1024, dtype=torch.double
        )
        x = lo + unit * (hi - lo)
        stds: list[float] = [
            float(s) for s in fn.evaluate_true(x).reshape(x.shape[0], -1).std(dim=0)
        ]
        if _num_constraints(fn) > 0:
            stds += [
                float(s)
                for s in fn.evaluate_slack_true(x).reshape(x.shape[0], -1).std(dim=0)
            ]
        return stds

    def _noise_std_scalar(self) -> float:
        """A single homoscedastic noise std for the Ax baseline: ``LENZ_NOISE`` times
        the objective's domain spread, applied uniformly to all outcomes (a float, so
        it needs no outcome-name matching). Matches the SARA oracle's noise scale. 0
        when ``LENZ_NOISE`` is unset."""
        fraction = _noise_fraction()
        stds = self._noise_std_base
        if fraction <= 0.0 or not stds or stds[0] <= 0.0:
            return 0.0
        return fraction * stds[0]

    def _outcomes(
        self, fn: BaseTestProblem, x: object, encoding: Encoding
    ) -> dict[str, float]:
        n_obj = _num_objectives(fn)
        n_con = _num_constraints(fn)
        out: dict[str, float] = {}
        objective_values = fn.evaluate_true(x).reshape(-1).tolist()  # pyre-ignore[16]
        for name, value in zip(
            self._objective_names(encoding, n_obj), objective_values
        ):
            out[name] = float(value)
        if n_con > 0:
            slacks = fn.evaluate_slack_true(x).reshape(-1).tolist()  # pyre-ignore[16]
            for name, value in zip(self._constraint_names(encoding, n_con), slacks):
                out[name] = float(value)
        return out

    def _param_names(self, dim: int) -> list[str]:
        if self.param_specs is not None:
            return [p.name for p in self.param_specs]
        return [f"x{i}" for i in range(dim)]

    def _objective_names(self, encoding: Encoding, n_obj: int) -> list[str]:
        if encoding is Encoding.UNIT:
            return [_UNIT_OBJECTIVE] if n_obj == 1 else [f"y{i}" for i in range(n_obj)]
        if self.objective_names is not None:
            return self.objective_names
        return (
            ["objective"]
            if n_obj == 1
            else [f"objective_{i + 1}" for i in range(n_obj)]
        )

    def _constraint_names(self, encoding: Encoding, n_con: int) -> list[str]:
        if encoding is not Encoding.UNIT and self.constraint_names is not None:
            return self.constraint_names
        return [f"c{i}" for i in range(n_con)]

    def agent_spec(self, encoding: Encoding) -> AgentSpec:
        fn = self._botorch
        dim = fn.dim
        lower, upper = fn.bounds[0].tolist(), fn.bounds[1].tolist()
        if encoding is Encoding.UNIT:
            params = [AgentParam(f"x{i}", 0.0, 1.0) for i in range(dim)]
        elif self.param_specs is not None:
            params = list(self.param_specs)
        else:
            params = [AgentParam(f"x{i}", lower[i], upper[i]) for i in range(dim)]
        direction = "min" if self.lower_is_better else "max"
        objectives = {
            name: direction
            for name in self._objective_names(encoding, _num_objectives(fn))
        }
        constraints = self._constraint_names(encoding, _num_constraints(fn))
        # The prior (domain context -> prior.md) is the whole distinction of the
        # with-prior arm. The UNIT / no-prior arm must stay blind, so never expose
        # the context there -- otherwise the "no prior" ablation secretly reads it.
        prior = None if encoding is Encoding.UNIT else self.context
        return AgentSpec(
            params=params,
            objectives=objectives,
            constraints=constraints,
            prior=prior,
        )

    def meta(self, encoding: Encoding = Encoding.NATIVE) -> ProblemMeta:
        return describe_problem(
            self.ax_problem(encoding), lower_is_better=self.lower_is_better
        )

    @cached_property
    def _botorch(self) -> BaseTestProblem:
        cls = self.test_problem_class
        if isinstance(cls, str):
            from botorch.test_functions import synthetic

            cls = getattr(synthetic, cls)
        return cls(**self.test_problem_kwargs)

    @cached_property
    def _native_problem(self) -> BenchmarkProblem:
        return create_problem_from_botorch(
            test_problem_class=self.test_problem_class,
            test_problem_kwargs=self.test_problem_kwargs,
            num_trials=self.num_trials,
            lower_is_better=self.lower_is_better,
            baseline_value=self.baseline_value,
            noise_std=self._noise_std_scalar(),
        )

    def _unit_problem(self) -> BenchmarkProblem:
        """A ``[0, 1]^d`` view of the same function -- same optimum / hypervolume /
        feasibility, just a rescaled input. ``BoTorchTestFunction``'s
        ``modified_bounds`` unnormalizes the cube back to native bounds before
        evaluating *every* output, so this works uniformly for single-objective,
        constrained, and multi-objective problems. The scoring anchors
        (optimal_value, baseline_value, worst_feasible) are invariant under an
        input rescale, so we reuse the native problem's."""
        fn = self._botorch
        dim = fn.dim
        n_obj = _num_objectives(fn)
        n_con = _num_constraints(fn)
        # Match the neutral names the oracle's evaluate(UNIT) returns, so the
        # RunLog's objective/constraint keys line up across both arms.
        outcome_names = self._objective_names(
            Encoding.UNIT, n_obj
        ) + self._constraint_names(Encoding.UNIT, n_con)
        search_space = SearchSpace(
            parameters=[
                RangeParameter(
                    name=f"x{i}",
                    parameter_type=ParameterType.FLOAT,
                    lower=0.0,
                    upper=1.0,
                )
                for i in range(dim)
            ]
        )
        test_function = BoTorchTestFunction(
            botorch_problem=fn,
            modified_bounds=[(0.0, 1.0)] * dim,
            outcome_names=outcome_names,
        )
        if n_obj > 1:
            opt_config, opt_metrics = get_moo_opt_config(
                outcome_names=outcome_names,
                ref_point=[float(v) for v in fn._ref_point],  # pyre-ignore[16]
                num_constraints=n_con,
                lower_is_better=self.lower_is_better,
                observe_noise_sd=False,
            )
        else:
            opt_config, opt_metrics = get_soo_opt_config(
                outcome_names=outcome_names,
                lower_is_better=self.lower_is_better,
                observe_noise_sd=False,
            )
        native = self._native_problem
        return BenchmarkProblem(
            name=self.key,
            search_space=search_space,
            optimization_config=opt_config,
            test_function=test_function,
            noise=GaussianNoise(noise_std=self._noise_std_scalar()),
            num_trials=self.num_trials,
            optimal_value=float(native.optimal_value),
            baseline_value=float(native.baseline_value),
            worst_feasible_value=native.worst_feasible_value,
            opt_config_metrics=opt_metrics,
        )


def _noise_fraction() -> float:
    """The observation-noise fraction from ``LENZ_NOISE`` (0 = noiseless)."""
    try:
        return float(os.environ.get("LENZ_NOISE", "0") or "0")
    except ValueError:
        return 0.0


def _num_objectives(fn: BaseTestProblem) -> int:
    return int(getattr(fn, "num_objectives", 1))


def _num_constraints(fn: BaseTestProblem) -> int:
    return int(getattr(fn, "num_constraints", 0))


def describe_problem(bp: BenchmarkProblem, *, lower_is_better: bool) -> ProblemMeta:
    """Read a problem's structure and scoring anchors off its Ax representation.

    Objectives come first in ``outcome_names`` and appended slack constraints
    last (Ax's convention), so counts alone recover which is which. The reference
    point (multi-objective only) is read from the underlying BoTorch problem."""
    oc = bp.optimization_config
    is_moo = isinstance(oc, MultiObjectiveOptimizationConfig)
    outcome_names = list(bp.test_function.outcome_names)
    n_con = len(oc.outcome_constraints)
    n_obj = len(outcome_names) - n_con
    direction = "min" if lower_is_better else "max"
    objectives = {name: direction for name in outcome_names[:n_obj]}
    constraints = outcome_names[n_obj:]
    worst_feasible = bp.worst_feasible_value
    if is_moo:
        botorch_problem = bp.test_function.botorch_problem  # pyre-ignore[16]
        ref_point = [float(v) for v in botorch_problem._ref_point]
        structure = "constrained_moo" if n_con else "moo"
        optimum = Optimum(
            value=None, max_hv=float(bp.optimal_value), worst_feasible=worst_feasible
        )
    else:
        ref_point = None
        structure = "constrained_soo" if n_con else "soo"
        optimum = Optimum(value=float(bp.optimal_value), worst_feasible=worst_feasible)
    return ProblemMeta(
        structure=structure,
        dim=len(bp.search_space.parameters),
        objectives=objectives,
        constraints=constraints,
        ref_point=ref_point,
        optimum=optimum,
        outcome_names=outcome_names,
    )
