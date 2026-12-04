# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for the pure Pareto and hypervolume helpers.

No GP fit is needed for the maximization transform, non-dominated mask,
reference-point inference, or hypervolume calculations.
"""

from __future__ import annotations

import unittest

import torch
from lenz.core.multi_objective import (
    hypervolume,
    infer_ref_point,
    maximization_objective_Y,
    pareto_mask,
)


class MaximizationFrameTest(unittest.TestCase):
    def test_selects_columns_and_applies_signs(self) -> None:
        # Y columns: [obj0, obj1, constraint]. Keep obj0 (max) and obj1 (min).
        Y = torch.tensor([[1.0, 2.0, 9.0], [4.0, 5.0, 9.0]], dtype=torch.double)
        out = maximization_objective_Y(Y, indices=[0, 1], signs=[1.0, -1.0])
        expected = torch.tensor([[1.0, -2.0], [4.0, -5.0]], dtype=torch.double)
        self.assertTrue(torch.allclose(out, expected))

    def test_single_minimized_objective_is_negated(self) -> None:
        Y = torch.tensor([[3.0], [1.0]], dtype=torch.double)
        out = maximization_objective_Y(Y, indices=[0], signs=[-1.0])
        self.assertTrue(
            torch.allclose(out, torch.tensor([[-3.0], [-1.0]], dtype=torch.double))
        )


class ParetoMaskTest(unittest.TestCase):
    def test_dominated_point_is_excluded(self) -> None:
        # maximization frame: [1,1] is dominated by [2,2]; [3,0] is not.
        Y = torch.tensor([[2.0, 2.0], [1.0, 1.0], [3.0, 0.0]], dtype=torch.double)
        mask = pareto_mask(Y)
        self.assertEqual(mask.tolist(), [True, False, True])

    def test_all_non_dominated(self) -> None:
        Y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.double)
        self.assertEqual(pareto_mask(Y).tolist(), [True, True])


class RefPointTest(unittest.TestCase):
    def test_ref_point_is_dominated_by_front(self) -> None:
        # maximization frame; nadir per dim = [2, 0]. The inferred ref must sit
        # at or below the nadir on every objective (so HV is well-defined).
        Y = torch.tensor([[2.0, 2.0], [3.0, 0.0]], dtype=torch.double)
        ref = infer_ref_point(Y)
        self.assertEqual(tuple(ref.shape), (2,))
        self.assertLessEqual(ref[0].item(), 2.0)
        self.assertLessEqual(ref[1].item(), 0.0)

    def test_handles_single_point(self) -> None:
        Y = torch.tensor([[1.0, 1.0]], dtype=torch.double)
        ref = infer_ref_point(Y)
        self.assertEqual(tuple(ref.shape), (2,))
        self.assertLess(ref[0].item(), 1.0)
        self.assertLess(ref[1].item(), 1.0)


class HypervolumeTest(unittest.TestCase):
    def test_known_hypervolume(self) -> None:
        # ref [0,0]; front {(2,1),(1,2)} → dominated area = 2 + 2 - 1 = 3.
        ref = torch.tensor([0.0, 0.0], dtype=torch.double)
        Y = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.double)
        self.assertAlmostEqual(hypervolume(ref, Y), 3.0, places=6)

    def test_dominated_points_do_not_change_hypervolume(self) -> None:
        ref = torch.tensor([0.0, 0.0], dtype=torch.double)
        front = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.double)
        with_dom = torch.tensor(
            [[2.0, 1.0], [1.0, 2.0], [0.5, 0.5]], dtype=torch.double
        )
        self.assertAlmostEqual(
            hypervolume(ref, front), hypervolume(ref, with_dom), places=6
        )

    def test_empty_front_is_zero(self) -> None:
        ref = torch.tensor([0.0, 0.0], dtype=torch.double)
        empty = torch.empty((0, 2), dtype=torch.double)
        self.assertEqual(hypervolume(ref, empty), 0.0)


if __name__ == "__main__":
    unittest.main()
