# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for the thin policy and run automation layer.

step/run are sugar over Frame: a fixed Policy (Sobol init schedule, batch,
stopping) plus a caller-supplied Python evaluator. v1 takes an in-process
callable; external command-based evaluators remain outside this interface.
"""

from __future__ import annotations

import unittest

import torch
from lenz.frame import Frame
from lenz.policy import Policy
from lenz.run import run, step
from lenz.space import Space
from lenz.types import Config, FAILED, FAILURE_KIND_OTHER, Metrics, OBSERVED, Range


def _space() -> Space:
    return Space({"x": Range(0.0, 1.0)})


def _quadratic(config: Config) -> Metrics:
    # maximized at x = 0.7
    return {"objective": -((config["x"] - 0.7) ** 2)}


def _n_observed(frame: Frame) -> int:
    return len([t for t in frame.trials if t.status == OBSERVED])


class PolicyTest(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = Policy()
        self.assertEqual(policy.q, 1)
        # warm-up size/seed default to the frame's Shelf (n_init = dim, seed = 42)
        self.assertIsNone(policy.n_init)
        self.assertIsNone(policy.seed)


class StepTest(unittest.TestCase):
    def test_init_phase_uses_sobol(self) -> None:
        frame = Frame(_space())
        trial = step(
            frame, _quadratic, Policy(n_init=3, num_restarts=2, raw_samples=16)
        )
        self.assertEqual(trial.status, OBSERVED)
        self.assertGreaterEqual(trial.config["x"], 0.0)
        self.assertLessEqual(trial.config["x"], 1.0)

    def test_model_phase_uses_suggest(self) -> None:
        frame = Frame(_space())
        policy = Policy(n_init=2, num_restarts=2, raw_samples=16)
        step(frame, _quadratic, policy)
        step(frame, _quadratic, policy)
        trial = step(frame, _quadratic, policy)  # past init → model-suggested
        self.assertEqual(trial.status, OBSERVED)
        self.assertEqual(len(frame.trials), 3)

    def test_evaluator_exception_marks_trial_failed_and_reraises(self) -> None:
        frame = Frame(_space())

        def evaluator(_config: Config) -> Metrics:
            raise RuntimeError("evaluation failed")

        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            step(frame, evaluator, Policy())

        self.assertEqual(len(frame.trials), 1)
        self.assertEqual(frame.trials[0].status, FAILED)
        self.assertEqual(frame.trials[0].metrics, {})
        self.assertEqual(frame.trials[0].failure_kind, FAILURE_KIND_OTHER)


class RunTest(unittest.TestCase):
    def test_run_reaches_budget(self) -> None:
        frame = Frame(_space())
        run(
            frame,
            _quadratic,
            Policy(n_init=3, max_trials=8, num_restarts=2, raw_samples=16),
        )
        self.assertEqual(_n_observed(frame), 8)

    def test_run_optimizes_toward_maximum(self) -> None:
        torch.manual_seed(0)
        frame = Frame(_space())
        run(
            frame,
            _quadratic,
            Policy(n_init=4, max_trials=14, seed=0, num_restarts=4, raw_samples=64),
        )
        best = frame.incumbent()
        self.assertAlmostEqual(best.config["x"], 0.7, delta=0.15)
