# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for Lenz acquisition construction and q/pending dispatch.

Uses an unfit GP for wiring checks so the tests stay fast.
"""

from __future__ import annotations

import unittest

import torch
from botorch.acquisition.analytic import LogExpectedImprovement, UpperConfidenceBound
from botorch.acquisition.joint_entropy_search import qJointEntropySearch
from botorch.acquisition.logei import (
    qLogExpectedImprovement,
    qLogNoisyExpectedImprovement,
    qLogProbabilityOfFeasibility,
)
from botorch.acquisition.max_value_entropy_search import qMaxValueEntropy
from botorch.acquisition.monte_carlo import (
    qProbabilityOfImprovement,
    qUpperConfidenceBound,
)
from botorch.acquisition.multi_objective.logei import (
    qLogExpectedHypervolumeImprovement,
    qLogNoisyExpectedHypervolumeImprovement,
)
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from lenz.core.acquisition import (
    build_acqf,
    build_constrained_acqf,
    build_moo_acqf,
    constraint_callables,
    get_acqf_classes,
)
from lenz.types import Constraint
from torch import Tensor


def _model_and_data() -> tuple[SingleTaskGP, Tensor, Tensor]:
    # Unfit GP — fine for acqf construction/wiring; skips the slow mll fit.
    train_X = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    train_Y = train_X.pow(2)
    gp = SingleTaskGP(
        train_X,
        train_Y,
        input_transform=Normalize(d=1),
        outcome_transform=Standardize(m=1),
    )
    return gp, train_X, train_Y


def _build(name: str, **kwargs: object) -> object:
    model, X, Y = _model_and_data()
    return build_acqf(model, name, X_baseline=X, y_train=Y, **kwargs)


def _model_list_and_data() -> tuple[ModelListGP, Tensor]:
    # Unfit ModelListGP: output 0 = objective, output 1 = a constraint metric.
    train_X = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    obj = train_X.pow(2)
    con = train_X - 0.5
    gp_o = SingleTaskGP(
        train_X, obj, input_transform=Normalize(d=1), outcome_transform=Standardize(m=1)
    )
    gp_c = SingleTaskGP(
        train_X, con, input_transform=Normalize(d=1), outcome_transform=Standardize(m=1)
    )
    return ModelListGP(gp_o, gp_c), train_X


def _ragged_model_list_and_data() -> tuple[ModelListGP, Tensor, list[Tensor]]:
    baseline = torch.tensor([[0.15], [0.55], [0.85]], dtype=torch.double)
    objective_X = torch.cat(
        [baseline, torch.tensor([[0.35]], dtype=torch.double)], dim=0
    )
    flops_X = torch.tensor(
        [[0.02], [0.12], [0.22], [0.32], [0.42], [0.62], [0.92]],
        dtype=torch.double,
    )
    latency_X = torch.tensor(
        [[0.05], [0.25], [0.45], [0.65], [0.95]], dtype=torch.double
    )
    outcome_data = [
        (objective_X, objective_X.pow(2)),
        (flops_X, 1.0 + flops_X),
        (latency_X, 2.0 - latency_X),
    ]
    gps = [
        SingleTaskGP(
            X,
            Y,
            input_transform=Normalize(d=1),
            outcome_transform=Standardize(m=1),
        )
        for X, Y in outcome_data
    ]
    return ModelListGP(*gps), baseline, [flops_X, latency_X]


class RegistryTest(unittest.TestCase):
    def test_lists_all_v1_acqfs(self) -> None:
        classes = get_acqf_classes()
        self.assertEqual(
            sorted(classes),
            ["logei", "lognei", "qjes", "qmes", "qpi", "ucb"],
        )

    def test_lognei_maps_to_mc_class(self) -> None:
        # noisy EI is MC-only (analytic LogNEI needs fixed observation noise)
        self.assertIs(get_acqf_classes()["lognei"], qLogNoisyExpectedImprovement)

    def test_unknown_acqf_raises(self) -> None:
        with self.assertRaises(ValueError):
            _build("nope")

    def test_pi_is_not_a_runtime_alias(self) -> None:
        with self.assertRaises(ValueError):
            _build("pi")


class AnalyticPathTest(unittest.TestCase):
    def test_logei_q1_is_analytic(self) -> None:
        self.assertIsInstance(_build("logei"), LogExpectedImprovement)

    def test_ucb_q1_is_analytic(self) -> None:
        self.assertIsInstance(_build("ucb", beta=1.5), UpperConfidenceBound)

    def test_qpi_q1_uses_mc_probability(self) -> None:
        self.assertIsInstance(_build("qpi"), qProbabilityOfImprovement)

    def test_maximize_flag_propagates(self) -> None:
        acqf = _build("logei", maximize=False)
        self.assertFalse(acqf.maximize)


class BatchPathTest(unittest.TestCase):
    def test_q_gt_1_switches_logei_to_mc(self) -> None:
        self.assertIsInstance(_build("logei", q=3), qLogExpectedImprovement)

    def test_lognei_is_always_mc(self) -> None:
        # both q=1 and q>1 use qLogNEI (no usable analytic for inferred noise)
        self.assertIsInstance(_build("lognei"), qLogNoisyExpectedImprovement)
        self.assertIsInstance(_build("lognei", q=2), qLogNoisyExpectedImprovement)

    def test_q_gt_1_switches_ucb_to_mc(self) -> None:
        self.assertIsInstance(_build("ucb", beta=2.0, q=2), qUpperConfidenceBound)

    def test_qpi_batch_uses_mc_probability(self) -> None:
        self.assertIsInstance(_build("qpi", q=2), qProbabilityOfImprovement)

    def test_qpi_pending_uses_mc_probability(self) -> None:
        pending = torch.tensor([[0.5]], dtype=torch.double)
        self.assertIsInstance(
            _build("qpi", x_pending=pending), qProbabilityOfImprovement
        )

    def test_qpi_values_are_probabilities_for_both_directions(self) -> None:
        x = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double)
        for maximize in (True, False):
            with self.subTest(maximize=maximize):
                values = _build("qpi", maximize=maximize)(x)
                self.assertTrue(bool(torch.isfinite(values).all()))
                self.assertTrue(bool((values >= 0.0).all()))
                self.assertTrue(bool((values <= 1.0).all()))

    def test_pending_switches_to_mc_even_at_q1(self) -> None:
        pending = torch.tensor([[0.5]], dtype=torch.double)
        self.assertIsInstance(
            _build("logei", x_pending=pending), qLogExpectedImprovement
        )

    def test_lognei_pending_switches_to_mc(self) -> None:
        pending = torch.tensor([[0.5]], dtype=torch.double)
        self.assertIsInstance(
            _build("lognei", x_pending=pending), qLogNoisyExpectedImprovement
        )


class MESPathTest(unittest.TestCase):
    """qMES construction: needs a candidate-set box; direction rides ``maximize``."""

    def _bounds(self) -> Tensor:
        return torch.tensor([[0.0], [1.0]], dtype=torch.double)  # 2 x d

    def test_qmes_builds(self) -> None:
        self.assertIsInstance(_build("qmes", bounds=self._bounds()), qMaxValueEntropy)

    def test_qmes_maximize_flag_propagates(self) -> None:
        acqf = _build("qmes", bounds=self._bounds(), maximize=False)
        self.assertFalse(acqf.maximize)

    def test_qmes_without_bounds_raises(self) -> None:
        with self.assertRaises(ValueError):
            _build("qmes")

    def test_qmes_evaluates_finite(self) -> None:
        acqf = _build("qmes", bounds=self._bounds())
        x = torch.tensor([[[0.3]], [[0.7]]], dtype=torch.double)  # b x q x d
        vals = acqf(x)
        self.assertEqual(vals.shape, (2,))
        self.assertTrue(bool(torch.isfinite(vals).all()))


class JESPathTest(unittest.TestCase):
    """Test qJES box sampling and the minimizing posterior transform."""

    def _bounds(self) -> Tensor:
        return torch.tensor([[0.0], [1.0]], dtype=torch.double)  # 2 x d

    def test_qjes_builds(self) -> None:
        self.assertIsInstance(
            _build("qjes", bounds=self._bounds()), qJointEntropySearch
        )

    def test_qjes_minimize_builds(self) -> None:
        self.assertIsInstance(
            _build("qjes", bounds=self._bounds(), maximize=False), qJointEntropySearch
        )

    def test_qjes_without_bounds_raises(self) -> None:
        with self.assertRaises(ValueError):
            _build("qjes")

    def test_qjes_evaluates_finite(self) -> None:
        acqf = _build("qjes", bounds=self._bounds())
        x = torch.tensor([[[0.3]], [[0.7]]], dtype=torch.double)  # b x q x d
        vals = acqf(x)
        self.assertEqual(vals.shape, (2,))
        self.assertTrue(bool(torch.isfinite(vals).all()))


class ConstraintCallableTest(unittest.TestCase):
    def test_upper_bound_callable_sign(self) -> None:
        calls = constraint_callables(
            [Constraint("c", upper=0.5)], {"objective": 0, "c": 1}
        )
        self.assertEqual(len(calls), 1)
        feasible = torch.tensor([[[0.0, 0.4]]], dtype=torch.double)  # c=0.4 <= 0.5
        infeasible = torch.tensor([[[0.0, 0.6]]], dtype=torch.double)
        self.assertLess(calls[0](feasible).item(), 0.0)
        self.assertGreater(calls[0](infeasible).item(), 0.0)

    def test_two_sided_makes_two_callables(self) -> None:
        calls = constraint_callables(
            [Constraint("c", lower=0.0, upper=1.0)], {"objective": 0, "c": 1}
        )
        self.assertEqual(len(calls), 2)


class ConstrainedAcqfTest(unittest.TestCase):
    def test_no_feasible_point_uses_probability_of_feasibility(self) -> None:
        model, X = _model_list_and_data()
        calls = constraint_callables(
            [Constraint("c", upper=0.5)], {"objective": 0, "c": 1}
        )
        acqf = build_constrained_acqf(
            model,
            "lognei",
            X_baseline=X,
            constraints=calls,
            feasible=False,
            num_outcomes=2,
        )
        self.assertIsInstance(acqf, qLogProbabilityOfFeasibility)

    def test_feasible_noisy_uses_constrained_qlognei(self) -> None:
        model, X = _model_list_and_data()
        calls = constraint_callables(
            [Constraint("c", upper=0.5)], {"objective": 0, "c": 1}
        )
        acqf = build_constrained_acqf(
            model,
            "lognei",
            X_baseline=X,
            constraints=calls,
            feasible=True,
            num_outcomes=2,
        )
        self.assertIsInstance(acqf, qLogNoisyExpectedImprovement)

    def test_feasible_logei_uses_constrained_qlogei(self) -> None:
        model, X = _model_list_and_data()
        calls = constraint_callables(
            [Constraint("c", upper=0.5)], {"objective": 0, "c": 1}
        )
        acqf = build_constrained_acqf(
            model,
            "logei",
            X_baseline=X,
            constraints=calls,
            feasible=True,
            num_outcomes=2,
            best_f=torch.tensor(1.0, dtype=torch.double),
        )
        self.assertIsInstance(acqf, qLogExpectedImprovement)

    def test_feasible_unknown_name_is_rejected(self) -> None:
        model, X = _model_list_and_data()
        calls = constraint_callables(
            [Constraint("c", upper=0.5)], {"objective": 0, "c": 1}
        )

        with self.assertRaisesRegex(ValueError, "unknown constrained improvement acqf"):
            build_constrained_acqf(
                model,
                "ucb",
                X_baseline=X,
                constraints=calls,
                feasible=True,
                num_outcomes=2,
            )

    def test_ragged_noisy_uses_only_the_explicit_objective_baseline(self) -> None:
        model, baseline, constraint_inputs = _ragged_model_list_and_data()
        calls = constraint_callables(
            [Constraint("flops", upper=1.7), Constraint("latency", upper=1.8)],
            {"objective": 0, "flops": 1, "latency": 2},
        )
        acqf = build_constrained_acqf(
            model,
            "lognei",
            X_baseline=baseline,
            constraints=calls,
            feasible=True,
            num_outcomes=3,
        )

        self.assertIsInstance(acqf, qLogNoisyExpectedImprovement)
        self.assertGreater(acqf.X_baseline.shape[0], 0)
        for row in acqf.X_baseline:
            is_objective_baseline = torch.isclose(row, baseline).all(dim=-1).any()
            self.assertTrue(bool(is_objective_baseline))
        for constraint_X in constraint_inputs:
            overlap = (
                torch.isclose(acqf.X_baseline.unsqueeze(1), constraint_X.unsqueeze(0))
                .all(dim=-1)
                .any()
            )
            self.assertFalse(bool(overlap))

        query = torch.tensor([[[0.3]], [[0.7]]], dtype=torch.double)
        values = acqf(query)
        self.assertEqual(values.shape, (2,))
        self.assertTrue(bool(torch.isfinite(values).all()))


def _moo_model(num_outputs: int = 2) -> tuple[ModelListGP, Tensor, Tensor]:
    """Unfit ModelListGP with ``num_outputs`` outcomes (objectives first, then a
    constraint). Returns (model, X, objective-front-in-maximization-frame)."""
    train_X = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    cols = [train_X.pow(2), 1.0 - train_X, train_X - 0.5][:num_outputs]
    gps = [
        SingleTaskGP(
            train_X,
            c,
            input_transform=Normalize(d=1),
            outcome_transform=Standardize(m=1),
        )
        for c in cols
    ]
    # both objectives maximized → maximization frame is just the two obj columns
    partition_Y = torch.cat([train_X.pow(2), 1.0 - train_X], dim=-1)
    return ModelListGP(*gps), train_X, partition_Y


class MOOAcqfTest(unittest.TestCase):
    def _ref(self) -> Tensor:
        return torch.tensor([-1.0, -1.0], dtype=torch.double)

    def test_lognehvi_maps_to_qlognehvi(self) -> None:
        model, X, _ = _moo_model(2)
        acqf = build_moo_acqf(
            model,
            "lognehvi",
            X_baseline=X,
            ref_point=self._ref(),
            objective_indices=[0, 1],
            objective_signs=[1.0, 1.0],
            num_outcomes=2,
        )
        self.assertIsInstance(acqf, qLogNoisyExpectedHypervolumeImprovement)

    def test_logehvi_maps_to_qlogehvi(self) -> None:
        model, X, partition_Y = _moo_model(2)
        acqf = build_moo_acqf(
            model,
            "logehvi",
            X_baseline=X,
            ref_point=self._ref(),
            objective_indices=[0, 1],
            objective_signs=[1.0, 1.0],
            num_outcomes=2,
            partition_Y=partition_Y,
        )
        self.assertIsInstance(acqf, qLogExpectedHypervolumeImprovement)

    def test_non_multi_objective_names_are_rejected(self) -> None:
        model, X, partition_Y = _moo_model(2)
        for name in ("logei", "qpi", "ucb"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "unknown multi-objective acqf"),
            ):
                build_moo_acqf(
                    model,
                    name,
                    X_baseline=X,
                    ref_point=self._ref(),
                    objective_indices=[0, 1],
                    objective_signs=[1.0, 1.0],
                    num_outcomes=2,
                    partition_Y=partition_Y,
                )

    def test_legacy_hypervolume_names_are_rejected(self) -> None:
        model, X, partition_Y = _moo_model(2)
        for name in ("ehvi", "nehvi", "qlogehvi", "noisy_logei"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "unknown multi-objective acqf"),
            ):
                build_moo_acqf(
                    model,
                    name,
                    X_baseline=X,
                    ref_point=self._ref(),
                    objective_indices=[0, 1],
                    objective_signs=[1.0, 1.0],
                    num_outcomes=2,
                    partition_Y=partition_Y,
                )

    def test_logehvi_without_partition_raises(self) -> None:
        model, X, _ = _moo_model(2)
        with self.assertRaises(ValueError):
            build_moo_acqf(
                model,
                "logehvi",
                X_baseline=X,
                ref_point=self._ref(),
                objective_indices=[0, 1],
                objective_signs=[1.0, 1.0],
                num_outcomes=2,
            )

    def test_constraints_pass_through_to_nehvi(self) -> None:
        # 3 outputs: 2 objectives + 1 constraint metric at index 2.
        model, X, _ = _moo_model(3)
        calls = constraint_callables(
            [Constraint("c", upper=0.5)], {"o0": 0, "o1": 1, "c": 2}
        )
        acqf = build_moo_acqf(
            model,
            "lognehvi",
            X_baseline=X,
            ref_point=self._ref(),
            objective_indices=[0, 1],
            objective_signs=[1.0, -1.0],
            num_outcomes=3,
            constraints=calls,
        )
        self.assertIsInstance(acqf, qLogNoisyExpectedHypervolumeImprovement)

    def test_nehvi_evaluates_finite(self) -> None:
        model, X, _ = _moo_model(2)
        acqf = build_moo_acqf(
            model,
            "lognehvi",
            X_baseline=X,
            ref_point=self._ref(),
            objective_indices=[0, 1],
            objective_signs=[1.0, 1.0],
            num_outcomes=2,
        )
        x = torch.tensor([[[0.3]], [[0.7]]], dtype=torch.double)  # b x q x d
        vals = acqf(x)
        self.assertEqual(vals.shape, (2,))
        self.assertTrue(bool(torch.isfinite(vals).all()))


class EvaluationSmokeTest(unittest.TestCase):
    def test_logei_evaluates_finite(self) -> None:
        acqf = _build("logei")
        x = torch.tensor([[[0.3]], [[0.7]]], dtype=torch.double)  # b x q x d
        vals = acqf(x)
        self.assertEqual(vals.shape, (2,))
        self.assertTrue(bool(torch.isfinite(vals).all()))

    def test_lognei_evaluates_finite(self) -> None:
        acqf = _build("lognei")
        x = torch.tensor([[[0.3]], [[0.7]]], dtype=torch.double)
        vals = acqf(x)
        self.assertEqual(vals.shape, (2,))
        self.assertTrue(bool(torch.isfinite(vals).all()))
