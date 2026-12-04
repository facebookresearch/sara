# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for acquisition optimization dispatch by space composition."""

from __future__ import annotations

import unittest

import torch
from lenz.core.acquisition import build_acqf
from lenz.core.model import fit


def _continuous_acqf() -> object:
    train_X = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    train_Y = train_X.pow(2)
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    model = fit(train_X, train_Y, bounds=bounds)
    return build_acqf(model, "logei", X_baseline=train_X, y_train=train_Y)


def _mixed_acqf() -> object:
    train_X = torch.tensor(
        [[0.1, 0.0], [0.5, 1.0], [0.9, 2.0], [0.3, 0.0], [0.7, 1.0], [0.2, 2.0]],
        dtype=torch.double,
    )
    train_Y = torch.tensor(
        [[0.2], [0.9], [0.5], [0.3], [0.8], [0.4]], dtype=torch.double
    )
    bounds = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.double)
    model = fit(train_X, train_Y, cat_dims=[1], bounds=bounds)
    return build_acqf(model, "logei", X_baseline=train_X, y_train=train_Y)


class ContinuousDispatchTest(unittest.TestCase):
    def test_continuous_candidate_in_bounds(self) -> None:
        from lenz.core.optimize import optimize

        bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
        cand, val = optimize(_continuous_acqf(), bounds, num_restarts=2, raw_samples=16)
        self.assertEqual(cand.shape, (1, 1))
        self.assertGreaterEqual(cand.item(), 0.0)
        self.assertLessEqual(cand.item(), 1.0)
        self.assertTrue(bool(torch.isfinite(val).all()))

    def test_q_batch_shape(self) -> None:
        from lenz.core.optimize import optimize

        bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
        train_X = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
        train_Y = train_X.clone()
        acqf = build_acqf(
            fit(train_X, train_Y, bounds=bounds),
            "logei",
            X_baseline=train_X,
            y_train=train_Y,
            q=2,
        )
        cand, _ = optimize(acqf, bounds, q=2, num_restarts=2, raw_samples=16)
        self.assertEqual(cand.shape, (2, 1))


class MixedDispatchTest(unittest.TestCase):
    def test_mixed_small_product_candidate_valid(self) -> None:
        from lenz.core.optimize import optimize

        bounds = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.double)
        cand, _ = optimize(
            _mixed_acqf(),
            bounds,
            discrete_levels={1: [0.0, 1.0, 2.0]},
            cat_dims=[1],
            num_restarts=2,
            raw_samples=16,
        )
        self.assertEqual(cand.shape, (1, 2))
        self.assertIn(round(cand[0, 1].item()), {0, 1, 2})
        self.assertGreaterEqual(cand[0, 0].item(), 0.0)
        self.assertLessEqual(cand[0, 0].item(), 1.0)

    def test_cap_falls_back_but_returns_valid_candidate(self) -> None:
        from lenz.core.optimize import optimize

        # max_combinations below the discrete product forces the alternating path.
        bounds = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.double)
        cand, _ = optimize(
            _mixed_acqf(),
            bounds,
            discrete_levels={1: [0.0, 1.0, 2.0]},
            cat_dims=[1],
            max_combinations=1,
            num_restarts=2,
            raw_samples=16,
        )
        self.assertEqual(cand.shape, (1, 2))
        self.assertIn(round(cand[0, 1].item()), {0, 1, 2})


class AxDefaultsTest(unittest.TestCase):
    def test_optimize_uses_ax_optimizer_defaults(self) -> None:
        import inspect

        from lenz.core.optimize import optimize

        params = inspect.signature(optimize).parameters
        self.assertEqual(params["num_restarts"].default, 20)
        self.assertEqual(params["raw_samples"].default, 1024)
        # fantasization (sequential greedy) on by default — for batch diversity
        self.assertTrue(params["sequential"].default)


class SequentialBatchTest(unittest.TestCase):
    def test_sequential_batch_returns_distinct_candidates(self) -> None:
        # sequential greedy conditions each pick on the previous (fantasies), so
        # a q-batch comes back diverse rather than collapsed onto one point.
        from lenz.core.optimize import optimize

        train_X = torch.rand(8, 2, dtype=torch.double)
        train_Y = train_X.sum(dim=-1, keepdim=True)
        bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
        model = fit(train_X, train_Y, bounds=bounds)
        acqf = build_acqf(model, "logei", X_baseline=train_X, y_train=train_Y, q=2)
        cand, _ = optimize(acqf, bounds, q=2, num_restarts=2, raw_samples=16)
        self.assertEqual(cand.shape, (2, 2))
        self.assertFalse(torch.allclose(cand[0], cand[1]))


class DiscreteDispatchTest(unittest.TestCase):
    def test_all_discrete_returns_enumerated_combo(self) -> None:
        from lenz.core.optimize import optimize

        # 2-D all-discrete grid; candidate must be one of the grid points.
        train_X = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 1.0]], dtype=torch.double
        )
        train_Y = torch.tensor([[0.1], [0.9], [0.3], [0.2]], dtype=torch.double)
        bounds = torch.tensor([[0.0, 0.0], [2.0, 1.0]], dtype=torch.double)
        model = fit(train_X, train_Y, cat_dims=[0, 1], bounds=bounds)
        acqf = build_acqf(model, "logei", X_baseline=train_X, y_train=train_Y)
        cand, _ = optimize(
            acqf,
            bounds,
            discrete_levels={0: [0.0, 1.0, 2.0], 1: [0.0, 1.0]},
            cat_dims=[0, 1],
        )
        self.assertEqual(cand.shape, (1, 2))
        self.assertIn(round(cand[0, 0].item()), {0, 1, 2})
        self.assertIn(round(cand[0, 1].item()), {0, 1})


def _continuous_2d_acqf() -> object:
    torch.manual_seed(0)
    train_X = torch.rand(10, 2, dtype=torch.double)
    # peak toward the (0.95, 0.95) corner, so LogEI rises toward the box corner.
    train_Y = -(
        (train_X[:, 0] - 0.95).pow(2) + (train_X[:, 1] - 0.95).pow(2)
    ).unsqueeze(-1)
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    model = fit(train_X, train_Y, bounds=bounds)
    return build_acqf(model, "logei", X_baseline=train_X, y_train=train_Y)


class EllipsoidTest(unittest.TestCase):
    def test_constraint_sign(self) -> None:
        from lenz.core.optimize import Ellipsoid

        e = Ellipsoid(
            dims=[0, 1],
            center=torch.tensor([0.5, 0.5], dtype=torch.double),
            radius=torch.tensor([0.2, 0.2], dtype=torch.double),
        )
        g = e.constraint()
        self.assertGreater(g(torch.tensor([0.5, 0.5], dtype=torch.double)).item(), 0.0)
        self.assertAlmostEqual(
            g(torch.tensor([0.7, 0.5], dtype=torch.double)).item(), 0.0, places=6
        )
        self.assertLess(g(torch.tensor([0.9, 0.9], dtype=torch.double)).item(), 0.0)

    def test_initial_conditions_feasible_and_shaped(self) -> None:
        from lenz.core.optimize import Ellipsoid

        e = Ellipsoid(
            dims=[0],
            center=torch.tensor([0.9, 0.3], dtype=torch.double),
            radius=torch.tensor([0.3], dtype=torch.double),
        )
        bounds = torch.tensor([[0.6, 0.0], [1.0, 1.0]], dtype=torch.double)
        ics = e.initial_conditions(bounds, num_restarts=8, q=1)
        self.assertEqual(ics.shape, (8, 1, 2))
        g = e.constraint()
        for row in range(8):
            self.assertGreaterEqual(g(ics[row, 0]).item(), -1e-9)  # inside the ellipse
        self.assertTrue(torch.all(ics >= bounds[0] - 1e-9))  # within the box
        self.assertTrue(torch.all(ics <= bounds[1] + 1e-9))
        self.assertTrue(torch.allclose(ics[0, 0], e.center))  # first IC = the center

    def test_ic_generator_honors_fixed_features(self) -> None:
        from lenz.core.optimize import Ellipsoid

        e = Ellipsoid(
            dims=[0],
            center=torch.tensor([0.5, 1.0], dtype=torch.double),
            radius=torch.tensor([0.2], dtype=torch.double),
        )
        bounds = torch.tensor([[0.3, 0.0], [0.7, 2.0]], dtype=torch.double)
        gen = e.ic_generator()
        ics = gen(
            acq_function=None,
            bounds=bounds,
            q=1,
            num_restarts=5,
            fixed_features={1: 2.0},
        )
        self.assertEqual(ics.shape, (5, 1, 2))
        self.assertTrue(torch.all(ics[..., 1] == 2.0))  # fixed dim pinned to its combo
        g = e.constraint()
        for row in range(5):
            self.assertGreaterEqual(g(ics[row, 0]).item(), -1e-9)  # free dim in ellipse


class EllipsoidOptimizeTest(unittest.TestCase):
    def test_2d_candidate_respects_ellipse_not_box_corner(self) -> None:
        from lenz.core.optimize import Ellipsoid, optimize

        c = torch.tensor([0.5, 0.5], dtype=torch.double)
        r = torch.tensor([0.3, 0.3], dtype=torch.double)
        bounds = torch.tensor([[0.2, 0.2], [0.8, 0.8]], dtype=torch.double)
        e = Ellipsoid(dims=[0, 1], center=c, radius=r)
        cand, _ = optimize(
            _continuous_2d_acqf(), bounds, num_restarts=10, raw_samples=64, ellipsoid=e
        )
        d2 = (((cand[0] - c) / r) ** 2).sum().item()
        self.assertLessEqual(d2, 1.05)  # inside the ellipse, not the box corner (d2->2)

    def test_mixed_candidate_inside_ellipse(self) -> None:
        from lenz.core.optimize import Ellipsoid, optimize

        c = torch.tensor([0.5, 1.0], dtype=torch.double)
        e = Ellipsoid(
            dims=[0], center=c, radius=torch.tensor([0.2], dtype=torch.double)
        )
        bounds = torch.tensor([[0.3, 0.0], [0.7, 2.0]], dtype=torch.double)
        cand, _ = optimize(
            _mixed_acqf(),
            bounds,
            discrete_levels={1: [0.0, 1.0, 2.0]},
            cat_dims=[1],
            ellipsoid=e,
        )
        self.assertEqual(cand.shape, (1, 2))
        self.assertLessEqual(abs(cand[0, 0].item() - 0.5) / 0.2, 1.0 + 1e-2)
        self.assertIn(round(cand[0, 1].item()), {0, 1, 2})

    def test_all_discrete_ellipsoid_falls_back_to_box(self) -> None:
        from lenz.core.optimize import Ellipsoid, optimize

        train_X = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 1.0]], dtype=torch.double
        )
        train_Y = torch.tensor([[0.1], [0.9], [0.3], [0.2]], dtype=torch.double)
        bounds = torch.tensor([[0.0, 0.0], [2.0, 1.0]], dtype=torch.double)
        model = fit(train_X, train_Y, cat_dims=[0, 1], bounds=bounds)
        acqf = build_acqf(model, "logei", X_baseline=train_X, y_train=train_Y)
        e = Ellipsoid(
            dims=[0],
            center=torch.tensor([1.0, 0.0], dtype=torch.double),
            radius=torch.tensor([1.0], dtype=torch.double),
        )
        # all-discrete cannot carry a nonlinear constraint -> box fallback, no crash.
        cand, _ = optimize(
            acqf,
            bounds,
            discrete_levels={0: [0.0, 1.0, 2.0], 1: [0.0, 1.0]},
            cat_dims=[0, 1],
            ellipsoid=e,
        )
        self.assertEqual(cand.shape, (1, 2))
        self.assertIn(round(cand[0, 0].item()), {0, 1, 2})

    def test_q_batch_is_sequential_and_inside_ellipse(self) -> None:
        from lenz.core.optimize import Ellipsoid, optimize

        # q>1 must use sequential greedy (like the box): distinct points, each in
        # the ellipse — not a collapsed or joint-only batch.
        torch.manual_seed(0)
        train_X = torch.rand(10, 2, dtype=torch.double)
        train_Y = train_X.sum(dim=-1, keepdim=True)
        bounds = torch.tensor([[0.2, 0.2], [0.8, 0.8]], dtype=torch.double)
        model = fit(train_X, train_Y, bounds=bounds)
        acqf = build_acqf(model, "logei", X_baseline=train_X, y_train=train_Y, q=2)
        c = torch.tensor([0.5, 0.5], dtype=torch.double)
        r = torch.tensor([0.3, 0.3], dtype=torch.double)
        e = Ellipsoid(dims=[0, 1], center=c, radius=r)
        cand, _ = optimize(acqf, bounds, q=2, ellipsoid=e)
        self.assertEqual(cand.shape, (2, 2))
        self.assertFalse(torch.allclose(cand[0], cand[1]))  # diverse batch
        for row in range(2):
            self.assertLessEqual((((cand[row] - c) / r) ** 2).sum().item(), 1.05)
