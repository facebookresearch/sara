# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Tests for the single-objective metric curves derived from a RunLog."""

from __future__ import annotations

import unittest

from lenz_bench.metrics import (
    best_value,
    cumulative_regret,
    hypervolume_trace,
    instantaneous_regret,
    per_trial_objective,
    simple_regret,
)
from lenz_bench.runlog import Optimum, RunLog, Trial


def _soo_log(
    values: list[float], direction: str = "min", optimum: float = 0.0
) -> RunLog:
    """A single-objective run whose objective 'y' takes the given per-trial values."""
    return RunLog(
        problem="toy",
        method="test",
        seed=0,
        structure="soo",
        dim=1,
        num_trials=len(values),
        objectives={"y": direction},
        constraints=[],
        ref_point=None,
        optimum=Optimum(value=optimum),
        trials=[
            Trial(
                i=i,
                config={"x": 0.0},
                observed={"y": v},
                oracle={"y": v},
                feasible=True,
            )
            for i, v in enumerate(values)
        ],
    )


class MetricsTest(unittest.TestCase):
    def test_best_value_minimization_is_running_min(self) -> None:
        log = _soo_log([5.0, 3.0, 4.0, 1.0, 2.0], direction="min")
        self.assertEqual(best_value(log), [5.0, 3.0, 3.0, 1.0, 1.0])

    def test_best_value_maximization_is_running_max(self) -> None:
        log = _soo_log([5.0, 3.0, 8.0, 1.0], direction="max")
        self.assertEqual(best_value(log), [5.0, 5.0, 8.0, 8.0])

    def test_simple_regret_minimization(self) -> None:
        log = _soo_log([5.0, 3.0, 1.0], direction="min", optimum=1.0)
        # best-so-far = [5,3,1]; regret = best - optimum
        self.assertEqual(simple_regret(log), [4.0, 2.0, 0.0])

    def test_simple_regret_maximization(self) -> None:
        log = _soo_log([2.0, 8.0, 5.0], direction="max", optimum=10.0)
        # best-so-far = [2,8,8]; regret = optimum - best
        self.assertEqual(simple_regret(log), [8.0, 2.0, 2.0])

    def test_instantaneous_regret_is_per_point_not_best_so_far(self) -> None:
        log = _soo_log([5.0, 3.0, 4.0], direction="min", optimum=1.0)
        # per-trial (not best-so-far): 5-1, 3-1, 4-1
        self.assertEqual(instantaneous_regret(log), [4.0, 2.0, 3.0])

    def test_cumulative_regret_sums_instantaneous(self) -> None:
        log = _soo_log([5.0, 3.0, 4.0], direction="min", optimum=1.0)
        # instantaneous = [4,2,3]; cumulative = [4,6,9]
        self.assertEqual(cumulative_regret(log), [4.0, 6.0, 9.0])

    def test_infeasible_trial_substituted_by_worst_feasible(self) -> None:
        # Constrained: trial 1 is infeasible with a tempting objective; it must be
        # replaced by worst_feasible so it never improves the best-so-far.
        log = RunLog(
            problem="toy",
            method="test",
            seed=0,
            structure="constrained_soo",
            dim=1,
            num_trials=3,
            objectives={"y": "min"},
            constraints=["c"],
            ref_point=None,
            optimum=Optimum(value=0.0, worst_feasible=100.0),
            trials=[
                Trial(
                    i=0,
                    config={},
                    observed={"y": 5.0},
                    oracle={"y": 5.0},
                    feasible=True,
                ),
                Trial(
                    i=1,
                    config={},
                    observed={"y": 0.5},
                    oracle={"y": 0.5},
                    feasible=False,
                ),
                Trial(
                    i=2,
                    config={},
                    observed={"y": 3.0},
                    oracle={"y": 3.0},
                    feasible=True,
                ),
            ],
        )
        self.assertEqual(per_trial_objective(log), [5.0, 100.0, 3.0])
        # The infeasible 0.5 must NOT become the best-so-far.
        self.assertEqual(best_value(log), [5.0, 5.0, 3.0])

    def test_hypervolume_2d_matches_hand_computation(self) -> None:
        # Two minimized objectives, ref [0, 0]. In maximization space the points
        # become (3, 1) and (1, 4); cumulative HV = [3, 6] (the second is the
        # union area 3 + 4 - 1 overlap).
        log = RunLog(
            problem="toy_moo",
            method="test",
            seed=0,
            structure="moo",
            dim=2,
            num_trials=2,
            objectives={"o1": "min", "o2": "min"},
            constraints=[],
            ref_point=[0.0, 0.0],
            optimum=Optimum(max_hv=6.0),
            trials=[
                Trial(
                    i=0,
                    config={},
                    observed={"o1": -3.0, "o2": -1.0},
                    oracle={"o1": -3.0, "o2": -1.0},
                    feasible=True,
                ),
                Trial(
                    i=1,
                    config={},
                    observed={"o1": -1.0, "o2": -4.0},
                    oracle={"o1": -1.0, "o2": -4.0},
                    feasible=True,
                ),
            ],
        )
        self.assertEqual(hypervolume_trace(log), [3.0, 6.0])

    def test_hypervolume_zero_when_nothing_dominates_ref(self) -> None:
        log = RunLog(
            problem="toy_moo",
            method="test",
            seed=0,
            structure="moo",
            dim=2,
            num_trials=1,
            objectives={"o1": "min", "o2": "min"},
            constraints=[],
            ref_point=[0.0, 0.0],
            optimum=Optimum(max_hv=1.0),
            # Objective values worse than the reference in max-space -> no volume.
            trials=[
                Trial(
                    i=0,
                    config={},
                    observed={"o1": 5.0, "o2": 5.0},
                    oracle={"o1": 5.0, "o2": 5.0},
                    feasible=True,
                )
            ],
        )
        self.assertEqual(hypervolume_trace(log), [0.0])

    def test_observed_source_reads_observed_values(self) -> None:
        log = RunLog(
            problem="toy",
            method="test",
            seed=0,
            structure="soo",
            dim=1,
            num_trials=1,
            objectives={"y": "min"},
            constraints=[],
            ref_point=None,
            optimum=Optimum(value=0.0),
            trials=[
                Trial(
                    i=0,
                    config={},
                    observed={"y": 9.0},
                    oracle={"y": 1.0},
                    feasible=True,
                )
            ],
        )
        self.assertEqual(per_trial_objective(log, source="oracle"), [1.0])
        self.assertEqual(per_trial_objective(log, source="observed"), [9.0])
