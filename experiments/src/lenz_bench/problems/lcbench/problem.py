# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""LCBench -- a learning-curve surrogate benchmark, one class parameterized by
dataset (the family). Each screened dataset is registered as ``lcbench_<name>``.

Maximizes final-epoch validation accuracy over a 7-D hyperparameter space. Unlike
the BoTorch problems this is surrogate-backed, so it is its own ``Problem``:

- baselines use ``ax_problem(NATIVE)`` -- Ax's early-stopping LCBench problem,
  described the same way (``describe_problem``) as any other;
- the agent oracle uses ``evaluate``: the no-prior arm (``UNIT``) maps the cube
  through the real per-parameter log/int scaling and reports a neutral ``y``; the
  with-prior arm (``NATIVE``) uses the real parameter names and reports
  ``validation_accuracy``.

The cube mapping and optimum lookup live in ``lenz_bench.lcbench``. Evaluation
uses this instance's cached Ax problem so a warm oracle retains the fitted forests.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
from typing import cast

from ax.benchmark.benchmark_problem import BenchmarkProblem
from ax.benchmark.problems.surrogate.lcbench import early_stopping as _early_stopping
from ax.benchmark.benchmark_test_function import BenchmarkTestFunction
from ax.benchmark.problems.surrogate.lcbench.early_stopping import (
    get_lcbench_early_stopping_benchmark_problem,
    LearningCurveBenchmarkTestFunction,
)
from ax.benchmark.problems.surrogate.lcbench.utils import (
    get_lcbench_optimization_config,
)
from ax.core.parameter import ParameterType, RangeParameter
from ax.core.search_space import SearchSpace
from ax.core.types import TParamValue
from lenz_bench import lcbench
from lenz_bench.encoding import Encoding
from lenz_bench.problem import (
    AgentParam,
    AgentSpec,
    describe_problem,
    Problem,
    ProblemMeta,
)
from torch import Tensor

from ax.benchmark.problems.surrogate.lcbench.utils import get_lcbench_parameter_names


def _preserve_declared_feature_order() -> None:
    """Fit LCBench surrogates on non-log features in declared parameter order.

    Public Ax <= 1.3.1 builds these columns with a set difference, so their order
    (and hence every fitted forest and prediction) depends on PYTHONHASHSEED. The
    upstream fix (Ax commit "Preserve declared feature order in LCBench
    surrogates", 2026-11-09) yields ``max_dropout, num_layers, weight_decay``;
    this wrapper reproduces it and is a no-op on fixed Ax versions.
    ponytail: remove once a public Ax release with the fix is pinned.
    """
    create = _early_stopping._create_surrogate_regressor
    if getattr(create, "_lenz_declared_order", False):
        return

    def ordered(*, numeric_columns, **kwargs):  # pyre-ignore[2, 3]
        wanted = set(numeric_columns)
        declared = [name for name in get_lcbench_parameter_names() if name in wanted]
        return create(numeric_columns=declared, **kwargs)

    ordered._lenz_declared_order = True  # pyre-ignore[16]
    _early_stopping._create_surrogate_regressor = ordered


_preserve_declared_feature_order()

# The with-prior arm reports accuracy under this real name; the no-prior arm uses
# the neutral "y".
_NATIVE_METRIC = "validation_accuracy"
_UNIT_METRIC = "y"
# The LCBench prior (HPO spec) shown to the with-prior SARA arm. Inline (like the
# reaction family's context constants) so the problem is self-contained -- no
# external file, no silent None on a bad path.
_LCBENCH_PRIOR = """# Prior knowledge for this tuning task

You are tuning a **funnel-shaped feed-forward neural network** (the layer widths taper from a maximum width down toward the output) trained with **SGD + cosine annealing of the learning rate (no warm restarts)**.
The objective is **validation accuracy on a held-out set, as a percentage (0-100) -- maximize it.**

## Search space

Seven hyperparameters.

| parameter | range | scale | type | what it does |
|---|---|---|---|---|
| `learning_rate` | 1e-4 .. 1e-1 | log | float | SGD step size |
| `batch_size` | 16 .. 512 | log | int | SGD minibatch size |
| `max_units` | 64 .. 1024 | log | int | width of the widest layer (the funnel's mouth) |
| `num_layers` | 1 .. 4 | linear | int | depth of the funnel |
| `momentum` | 0.1 .. 0.99 | log | float | SGD momentum |
| `weight_decay` | 1e-5 .. 1e-1 | linear | float | L2 regularization strength |
| `max_dropout` | 0.0 .. 1.0 | linear | float | dropout rate cap |
"""


def _lcbench_prior() -> str | None:
    return _LCBENCH_PRIOR


class _UnitLCBenchTestFunction(BenchmarkTestFunction):
    """Unit-cube view of one retained native LCBench surrogate."""

    def __init__(self, native: LearningCurveBenchmarkTestFunction) -> None:
        super().__init__(outcome_names=[_UNIT_METRIC], n_steps=native.n_steps)
        self.native = native

    def evaluate_true(self, params: Mapping[str, TParamValue]) -> Tensor:
        return self.native.evaluate_true(self._native_params(params))

    def step_runtime(self, params: Mapping[str, TParamValue]) -> float:
        return self.native.step_runtime(self._native_params(params))

    @staticmethod
    def _native_params(
        params: Mapping[str, TParamValue],
    ) -> dict[str, float | int]:
        unit = {f"x{index}": float(params[f"x{index}"]) for index in range(lcbench.DIM)}
        return lcbench.unit_to_native(unit)


# Screened LCBench datasets (see README): dionis is the headline, covertype #2.
LCBENCH_DATASETS: list[str] = [
    "dionis",
    "covertype",
    "helena",
    "jannis",
    "higgs",
    "MiniBooNE",
    "airlines",
    "Fashion-MNIST",
    "adult",
    "albert",
    "christine",
    "jasmine",
]


class LCBenchProblem(Problem):
    """One LCBench dataset as a benchmark problem (maximize validation accuracy)."""

    def __init__(self, dataset: str) -> None:
        self.dataset = dataset
        self.key = f"lcbench_{dataset}"
        self.num_trials = lcbench.BUDGET
        self.encodings = (Encoding.NATIVE, Encoding.UNIT)

    def ax_problem(
        self, encoding: Encoding = Encoding.NATIVE, seed: int | None = None
    ) -> BenchmarkProblem:
        if encoding is Encoding.NATIVE:
            return self._native
        if encoding is Encoding.UNIT:
            return self._unit
        raise ValueError(f"{self.key}: unsupported encoding {encoding}")

    def evaluate(
        self,
        config: Mapping[str, float],
        encoding: Encoding,
        seed: int | None = None,
        noise_fraction: float = 0.0,
    ) -> dict[str, float]:
        # noise_fraction accepted for the uniform oracle contract; LCBench is a
        # surrogate lookup, run noiseless (not part of the noisy sweep).
        if encoding is Encoding.UNIT:
            native = lcbench.unit_to_native(config)
            return {_UNIT_METRIC: self._evaluate_native(native)}
        native = lcbench.prepare_native(config)
        return {_NATIVE_METRIC: self._evaluate_native(native)}

    def _evaluate_native(self, native: Mapping[str, float | int]) -> float:
        curve = self._native.test_function.evaluate_true(dict(native))
        return float(curve[0, -1])

    def meta(self, encoding: Encoding = Encoding.NATIVE) -> ProblemMeta:
        return describe_problem(self.ax_problem(encoding), lower_is_better=False)

    def agent_spec(self, encoding: Encoding) -> AgentSpec:
        if encoding is Encoding.UNIT:
            params = [AgentParam(f"x{i}", 0.0, 1.0) for i in range(lcbench.DIM)]
            return AgentSpec(params, {_UNIT_METRIC: "max"}, [], None)
        params = [
            AgentParam(p.name, p.lower, p.upper, log_scale=p.log, integer=p.is_int)
            for p in lcbench.LCBENCH_PARAMS
        ]
        return AgentSpec(params, {_NATIVE_METRIC: "max"}, [], _lcbench_prior())

    @cached_property
    def _native(self) -> BenchmarkProblem:
        return get_lcbench_early_stopping_benchmark_problem(
            dataset_name=self.dataset, num_trials=self.num_trials
        )

    @cached_property
    def _unit(self) -> BenchmarkProblem:
        native = self._native
        native_test_function = cast(
            LearningCurveBenchmarkTestFunction, native.test_function
        )
        test_function = _UnitLCBenchTestFunction(native=native_test_function)
        optimization_config, opt_config_metrics = get_lcbench_optimization_config(
            metric_name=_UNIT_METRIC,
            observe_noise_sd=False,
            use_map_metric=True,
        )
        search_space = SearchSpace(
            parameters=[
                RangeParameter(
                    name=f"x{index}",
                    parameter_type=ParameterType.FLOAT,
                    lower=0.0,
                    upper=1.0,
                )
                for index in range(lcbench.DIM)
            ]
        )
        return BenchmarkProblem(
            name=f"{native.name}::unit",
            search_space=search_space,
            optimization_config=optimization_config,
            num_trials=native.num_trials,
            optimal_value=native.optimal_value,
            baseline_value=native.baseline_value,
            worst_feasible_value=native.worst_feasible_value,
            test_function=test_function,
            noise=native.noise,
            step_runtime_function=test_function.step_runtime,
            opt_config_metrics=opt_config_metrics,
        )


def lcbench_problems() -> list[LCBenchProblem]:
    """One ``LCBenchProblem`` per screened dataset (registered as ``lcbench_<d>``)."""
    return [LCBenchProblem(dataset) for dataset in LCBENCH_DATASETS]
