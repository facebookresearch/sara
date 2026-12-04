# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for model diagnostics and ``Frame.diagnostics``.

Uses small data and few samples to cover hyperparameters, cross-validation R²,
and Sobol sensitivity quickly.
"""

from __future__ import annotations

import unittest

import torch
from lenz.core.diagnostics import cv_r2, hyperparameters, sobol_sensitivity
from lenz.core.kernel import resolve_kernel
from lenz.core.model import fit
from lenz.frame import Frame
from lenz.space import Space
from lenz.types import Objective, Range, Shelf


def _fitted_model() -> object:
    # y depends on x0, is independent of x1.
    torch.manual_seed(0)
    X = torch.rand(10, 2, dtype=torch.double)
    Y = X[:, :1].clone()  # y = x0
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    return fit(X, Y, bounds=bounds)


_BOUNDS = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)


class HyperparametersTest(unittest.TestCase):
    def test_reports_noise_and_lengthscales(self) -> None:
        hp = hyperparameters(_fitted_model())
        self.assertIsInstance(hp["noise"], float)
        self.assertEqual(len(hp["lengthscales"]), 2)
        # x0 drives y, x1 is inert → x0 has the much smaller lengthscale
        self.assertLess(hp["lengthscales"][0], hp["lengthscales"][1])

    def test_composite_kernel_reports_active_dimensions_per_leaf(self) -> None:
        space = Space({"a": Range(0.0, 1.0), "b": Range(0.0, 1.0)})
        plan = resolve_kernel(
            expression={
                "op": "add",
                "terms": [
                    {"kernel": "matern", "dimensions": ["a"]},
                    {"kernel": "rbf", "dimensions": ["b"]},
                ],
            },
            space=space,
        )
        torch.manual_seed(0)
        X = torch.rand(8, 2, dtype=torch.double)
        model = fit(X, X[:, :1], bounds=_BOUNDS, kernel_plan=plan)

        components = hyperparameters(model)["kernel_components"]

        self.assertEqual(
            [component["active_dims"] for component in components], [[0], [1]]
        )
        self.assertEqual(
            [component["kernel"] for component in components],
            ["MaternKernel", "RBFKernel"],
        )


class CvR2Test(unittest.TestCase):
    def test_r2_high_for_learnable_function(self) -> None:
        r2 = cv_r2(_fitted_model())
        self.assertLessEqual(r2, 1.0)
        self.assertGreater(r2, 0.0)  # y=x0 is easily learned


class SobolSensitivityTest(unittest.TestCase):
    def test_active_dim_dominates_and_sign_positive(self) -> None:
        sens = sobol_sensitivity(_fitted_model(), _BOUNDS, num_samples=512, seed=0)
        self.assertEqual(len(sens), 2)
        # x0 drives the output; x1 is inert
        self.assertGreater(abs(sens[0]), abs(sens[1]))
        # y increases in x0 → positive signed sensitivity
        self.assertGreater(sens[0], 0.0)


class StudyDiagnosticsTest(unittest.TestCase):
    def test_diagnostics_report_shape(self) -> None:
        frame = Frame(
            Space({"a": Range(0.0, 1.0), "b": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("y")]),
        )
        torch.manual_seed(0)
        for _ in range(8):
            a, b = float(torch.rand(())), float(torch.rand(()))
            config = {"a": a, "b": b}
            frame.submit(config)
            frame.observe(config, {"y": a})  # y = a
        report = frame.diagnostics(num_sobol_samples=256)
        self.assertEqual(report["objective"], "y")
        self.assertLessEqual(report["cv_r2"], 1.0)
        self.assertIn("a", report["sensitivity"])
        self.assertIn("b", report["sensitivity"])
        # the active parameter is the more sensitive one
        self.assertGreater(
            abs(report["sensitivity"]["a"]), abs(report["sensitivity"]["b"])
        )

    def test_diagnostics_can_target_tracked_outcome_and_names_kernel_dims(self) -> None:
        frame = Frame(
            Space({"a": Range(0.0, 1.0), "b": Range(0.0, 1.0)}),
            Shelf(objectives=[Objective("y")], tracked_metrics=["duration"]),
        )
        frame.set_kernel({"kernel": "matern", "dimensions": ["a"]}, outcome="duration")
        for i in range(6):
            a = i / 5
            config = {"a": a, "b": 1.0 - a}
            frame.submit(config)
            frame.observe(config, {"y": a, "duration": 10.0 + a})

        report = frame.diagnostics(num_sobol_samples=64, outcome="duration")

        self.assertEqual(report["outcome"], "duration")
        self.assertEqual(report["kernel_components"][0]["dimensions"], ["a"])
