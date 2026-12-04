# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Tests for LCBench evaluation through one retained surrogate."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from ax.benchmark.noise import GaussianNoise
from lenz_bench import lcbench
from lenz_bench.encoding import Encoding
from lenz_bench.lcbench import accuracy_runtime_pareto_indices
from lenz_bench.problems.lcbench.problem import LCBenchProblem


class _TestFunction:
    def __init__(self) -> None:
        self.configs: list[dict[str, float | int]] = []
        self.n_steps = 2

    def evaluate_true(self, config: dict[str, float | int]) -> torch.Tensor:
        self.configs.append(config)
        return torch.tensor([[10.0, 20.0]], dtype=torch.double)

    def step_runtime(self, config: dict[str, float | int]) -> float:
        self.configs.append(config)
        return 1.25


class _BenchmarkProblem:
    def __init__(self) -> None:
        self.name = "LCBench::dionis"
        self.test_function = _TestFunction()
        self.num_trials = 80
        self.optimal_value = 90.0
        self.baseline_value = 50.0
        self.worst_feasible_value = None
        self.noise = GaussianNoise(noise_std=0.0)


class LCBenchProblemTest(unittest.TestCase):
    def test_accuracy_runtime_pareto_indices(self) -> None:
        indices = accuracy_runtime_pareto_indices(
            accuracies=[80.0, 85.0, 84.0, 90.0, 82.0],
            runtimes=[10.0, 20.0, 20.0, 50.0, 30.0],
        )

        self.assertEqual(indices, [0, 1, 3])

    def test_accuracy_runtime_pareto_indices_rejects_mismatched_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "must have the same length"):
            accuracy_runtime_pareto_indices([80.0], [10.0, 20.0])

    def test_unit_ax_problem_reuses_and_maps_the_native_surrogate(self) -> None:
        benchmark = _BenchmarkProblem()
        unit_config = {f"x{index}": 0.5 for index in range(lcbench.DIM)}
        with patch(
            "lenz_bench.problems.lcbench.problem."
            "get_lcbench_early_stopping_benchmark_problem",
            return_value=benchmark,
        ) as build:
            problem = LCBenchProblem("dionis")
            unit_problem = problem.ax_problem(Encoding.UNIT)
            curve = unit_problem.test_function.evaluate_true(unit_config)
            runtime_function = unit_problem.step_runtime_function
            if runtime_function is None:
                self.fail("unit LCBench problem must preserve the runtime function")
            runtime = runtime_function(unit_config)

        expected_native = lcbench.unit_to_native(unit_config)
        self.assertEqual(curve.tolist(), [[10.0, 20.0]])
        self.assertEqual(runtime, 1.25)
        self.assertEqual(benchmark.test_function.configs, [expected_native] * 2)
        self.assertEqual(list(unit_problem.test_function.outcome_names), ["y"])
        self.assertEqual(build.call_count, 1)
        self.assertIs(problem.ax_problem(Encoding.NATIVE), benchmark)
        self.assertIs(problem.ax_problem(Encoding.UNIT), unit_problem)
        self.assertEqual(problem.meta(Encoding.UNIT).objectives, {"y": "max"})
        for parameter in unit_problem.search_space.parameters.values():
            self.assertEqual(parameter.lower, 0.0)
            self.assertEqual(parameter.upper, 1.0)

    def test_reuses_fitted_benchmark_for_native_evaluations(self) -> None:
        benchmark = _BenchmarkProblem()
        config = {
            "batch_size": 64.0,
            "max_dropout": 0.5,
            "max_units": 256.0,
            "num_layers": 3.0,
            "learning_rate": 0.01,
            "momentum": 0.5,
            "weight_decay": 0.001,
        }
        with (
            patch(
                "lenz_bench.problems.lcbench.problem."
                "get_lcbench_early_stopping_benchmark_problem",
                return_value=benchmark,
            ) as build,
            patch(
                "lenz_bench.problems.lcbench.problem.lcbench.evaluate",
                side_effect=AssertionError("cold evaluator must not be used"),
            ),
        ):
            problem = LCBenchProblem("dionis")
            first = problem.evaluate(config, Encoding.NATIVE)
            second = problem.evaluate(config, Encoding.NATIVE)

        self.assertEqual(first, {"validation_accuracy": 20.0})
        self.assertEqual(second, first)
        self.assertEqual(build.call_count, 1)
        self.assertEqual(len(benchmark.test_function.configs), 2)

    def test_unit_evaluation_uses_same_fitted_benchmark(self) -> None:
        benchmark = _BenchmarkProblem()
        unit = {f"x{i}": 0.5 for i in range(7)}
        with (
            patch(
                "lenz_bench.problems.lcbench.problem."
                "get_lcbench_early_stopping_benchmark_problem",
                return_value=benchmark,
            ),
            patch(
                "lenz_bench.problems.lcbench.problem.lcbench.evaluate",
                side_effect=AssertionError("cold evaluator must not be used"),
            ),
        ):
            result = LCBenchProblem("dionis").evaluate(unit, Encoding.UNIT)

        self.assertEqual(result, {"y": 20.0})
        native = benchmark.test_function.configs[0]
        self.assertIsInstance(native["batch_size"], int)
        self.assertIsInstance(native["max_units"], int)
        self.assertIsInstance(native["num_layers"], int)


if __name__ == "__main__":
    unittest.main()
