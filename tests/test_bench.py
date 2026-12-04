# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for Lenz benchmark handles, examples, and the evaluator ABI.

v1 is report-in only; the example benchmarks ship in-process Python evaluators.
The JSON evaluator ABI (for the deferred CommandEvaluator) is round-trip tested.
"""

from __future__ import annotations

import math
import unittest

from lenz.bench.evaluator import (
    EvalResult,
    request_from_json,
    request_to_json,
    result_from_json,
    result_to_json,
)
from lenz.bench.handle import make_frame, resolve
from lenz.bench.registry import get_benchmarks
from lenz.run import run
from lenz.types import OBSERVED


class RegistryTest(unittest.TestCase):
    def test_lists_example_benchmarks(self) -> None:
        names = get_benchmarks()
        self.assertIn("branin", names)
        self.assertIn("hartmann6", names)

    def test_resolve_unknown_raises(self) -> None:
        with self.assertRaises(KeyError):
            resolve("nope")


class ResolveTest(unittest.TestCase):
    def test_branin_spec(self) -> None:
        spec = resolve("branin")
        self.assertEqual(spec.space.names, ["x1", "x2"])
        self.assertTrue(spec.minimize)
        self.assertIsNotNone(spec.evaluator)

    def test_hartmann6_spec(self) -> None:
        spec = resolve("hartmann6")
        self.assertEqual(spec.space.dim, 6)
        self.assertTrue(spec.minimize)


class EvaluatorTest(unittest.TestCase):
    def test_branin_evaluator_matches_known_optimum(self) -> None:
        spec = resolve("branin")
        assert spec.evaluator is not None
        value = spec.evaluator({"x1": -math.pi, "x2": 12.275})["branin"]
        self.assertAlmostEqual(value, 0.397887, places=4)


class AbiRoundTripTest(unittest.TestCase):
    def test_result_round_trip(self) -> None:
        result = EvalResult(metrics={"objective": 1.5}, status="ok")
        restored = result_from_json(result_to_json(result))
        self.assertEqual(restored.metrics, {"objective": 1.5})
        self.assertEqual(restored.status, "ok")

    def test_request_round_trip(self) -> None:
        config = {"x1": -1.0, "x2": 2.0}
        self.assertEqual(request_from_json(request_to_json(config)), config)


class EndToEndTest(unittest.TestCase):
    def test_run_a_benchmark_to_budget(self) -> None:
        spec = resolve("branin")
        frame = make_frame(spec)
        assert spec.evaluator is not None
        from lenz.policy import Policy

        run(frame, spec.evaluator, Policy(n_init=5, max_trials=10, seed=0))
        observed = [t for t in frame.trials if t.status == OBSERVED]
        self.assertEqual(len(observed), 10)
        self.assertTrue(math.isfinite(frame.incumbent().metrics["branin"]))
