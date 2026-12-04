# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for the Lenz GP fit and prediction spine.

Guards the design's silent-bug zone: input Normalize must be attached with the
*current* (fixed) bounds, and the outcome posterior must come back in ORIGINAL
metric units (Standardize un-applied).
"""

from __future__ import annotations

import unittest

import torch
from botorch.models import MixedSingleTaskGP, ModelListGP, SingleTaskGP
from botorch.models.transforms.input import Normalize
from lenz.concept_help import KERNEL_TOPIC
from lenz.core.kernel import resolve_kernel, resolve_kernel_policy
from lenz.core.model import (
    condition_on_crashes,
    fit,
    fit_model_list,
    pessimistic_crash_outcomes,
)
from lenz.core.predict import predict
from lenz.space import Space
from lenz.types import Choice, KernelPolicy, Range
from torch import Tensor


def _continuous_data() -> tuple[Tensor, Tensor, Tensor]:
    # 1-D, y shifted far from zero so a missing un-standardize is obvious.
    train_X = torch.linspace(0.0, 1.0, 7, dtype=torch.double).unsqueeze(-1)
    train_Y = 100.0 + 10.0 * train_X
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    return train_X, train_Y, bounds


def _mixed_data() -> tuple[Tensor, Tensor, Tensor]:
    train_X = torch.tensor(
        [[0.1, 0.0], [0.5, 1.0], [0.9, 2.0], [0.3, 0.0], [0.7, 1.0], [0.2, 2.0]],
        dtype=torch.double,
    )
    train_Y = torch.tensor(
        [[0.2], [0.9], [0.5], [0.3], [0.8], [0.4]], dtype=torch.double
    )
    bounds = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.double)
    return train_X, train_Y, bounds


def _ragged_outcome_data() -> tuple[list[tuple[Tensor, Tensor]], Tensor]:
    objective_X = torch.linspace(0.0, 1.0, 5, dtype=torch.double).unsqueeze(-1)
    flops_X = torch.linspace(0.0, 1.0, 8, dtype=torch.double).unsqueeze(-1)
    latency_X = torch.linspace(0.1, 0.9, 4, dtype=torch.double).unsqueeze(-1)
    training_data = [
        (objective_X, 10.0 + objective_X),
        (flops_X, 100_000.0 + 50_000.0 * flops_X),
        (latency_X, 2.0 + latency_X.pow(2)),
    ]
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    return training_data, bounds


def _kernel_space() -> Space:
    return Space(
        {
            "embedding_dim": Range(16, 256, type="int"),
            "dataset_size": Range(1_000, 100_000, type="int"),
            "learning_rate": Range(0.0001, 0.1, log_scale=True),
            "optimizer": Choice(["adam", "sgd"]),
        }
    )


class KernelCompilerTest(unittest.TestCase):
    def test_leaf_may_use_a_subset_of_dimensions(self) -> None:
        plan = resolve_kernel(
            {
                "kernel": "matern",
                "nu": 1.5,
                "dimensions": ["dataset_size", "embedding_dim"],
            },
            _kernel_space(),
        )

        self.assertEqual(
            plan.expression,
            {
                "kernel": "matern",
                "nu": 1.5,
                "dimensions": ["embedding_dim", "dataset_size"],
            },
        )
        kernel = plan.build()
        self.assertEqual(type(kernel).__name__, "ScaleKernel")
        base_kernel = kernel.base_kernel
        active_dims = base_kernel.active_dims
        self.assertIsInstance(active_dims, Tensor)
        if not isinstance(active_dims, Tensor):
            self.fail("resolved leaves must select their encoded columns")
        self.assertEqual(active_dims.tolist(), [0, 1])

    def test_grouped_shorthand_collapses_identical_specs(self) -> None:
        plan = resolve_kernel(
            {
                "composition": "product",
                "default": {"kernel": "matern", "nu": 2.5},
                "by_dimension": {"learning_rate": {"kernel": "rbf"}},
            },
            _kernel_space(),
        )

        self.assertEqual(
            plan.expression,
            {
                "op": "product",
                "terms": [
                    {
                        "kernel": "matern",
                        "nu": 2.5,
                        "dimensions": ["embedding_dim", "dataset_size"],
                    },
                    {"kernel": "rbf", "dimensions": ["learning_rate"]},
                    {"kernel": "categorical", "dimensions": ["optimizer"]},
                ],
            },
        )

    def test_nested_add_and_product_have_identifiable_scales(self) -> None:
        plan = resolve_kernel(
            {
                "op": "add",
                "terms": [
                    {"kernel": "matern", "dimensions": ["embedding_dim"]},
                    {
                        "op": "product",
                        "terms": [
                            {"kernel": "rbf", "dimensions": ["learning_rate"]},
                            {
                                "kernel": "categorical",
                                "dimensions": ["optimizer"],
                            },
                        ],
                    },
                ],
            },
            _kernel_space(),
        )

        kernel = plan.build()
        self.assertEqual(type(kernel).__name__, "AdditiveKernel")
        terms = list(kernel.kernels)
        self.assertEqual([type(term).__name__ for term in terms], ["ScaleKernel"] * 2)
        product = terms[1].base_kernel
        self.assertEqual(type(product).__name__, "ProductKernel")

    def test_build_returns_independent_modules(self) -> None:
        plan = resolve_kernel(
            {"kernel": "rbf", "dimensions": ["learning_rate"]},
            _kernel_space(),
        )

        first = plan.build()
        second = plan.build()
        self.assertIsNot(first, second)
        self.assertIsNot(first.base_kernel, second.base_kernel)
        self.assertNotEqual(
            first.raw_outputscale.data_ptr(),
            second.raw_outputscale.data_ptr(),
        )

    def test_policy_uses_override_then_falls_back_to_default(self) -> None:
        policy = KernelPolicy(
            default={"kernel": "matern", "dimensions": ["embedding_dim"]},
            by_outcome={
                "duration": {
                    "kernel": "rbf",
                    "dimensions": ["dataset_size"],
                }
            },
        )
        space = _kernel_space()

        duration = resolve_kernel_policy(policy, space, "duration")
        performance = resolve_kernel_policy(policy, space, "performance")
        self.assertIsNotNone(duration)
        self.assertIsNotNone(performance)
        if duration is None or performance is None:
            self.fail("configured kernel policies must resolve")
        self.assertEqual(duration.expression["kernel"], "rbf")
        self.assertEqual(performance.expression["kernel"], "matern")

    def test_canonical_json_and_fingerprint_are_stable(self) -> None:
        first = resolve_kernel(
            {
                "kernel": "matern",
                "dimensions": ["dataset_size", "embedding_dim"],
                "nu": 2.5,
            },
            _kernel_space(),
        )
        second = resolve_kernel(
            {
                "nu": 2.5,
                "dimensions": ["embedding_dim", "dataset_size"],
                "kernel": "matern",
            },
            _kernel_space(),
        )

        self.assertEqual(first.canonical_json, second.canonical_json)
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_rejects_invalid_expressions(self) -> None:
        space = _kernel_space()
        invalid = [
            {"kernel": "rbf", "dimensions": ["missing"]},
            {"kernel": "rbf", "dimensions": ["optimizer"]},
            {"kernel": "categorical", "dimensions": ["embedding_dim"]},
            {"kernel": "matern", "nu": 3.5, "dimensions": ["embedding_dim"]},
            {
                "kernel": "matern",
                "dimensions": ["embedding_dim", "embedding_dim"],
            },
            {
                "op": "add",
                "terms": [{"kernel": "rbf", "dimensions": ["learning_rate"]}],
            },
            {
                "composition": "product",
                "default": {
                    "kernel": "matern",
                    "dimensions": ["embedding_dim"],
                },
            },
            {
                "composition": "product",
                "default": {"kernel": "matern"},
                "by_dimension": {"learning_rate": None},
            },
            {
                "composition": "product",
                "default": {"kernel": "matern"},
                "by_dimension": {
                    "learning_rate": {
                        "kernel": "rbf",
                        "dimensions": ["learning_rate"],
                    }
                },
            },
        ]

        for expression in invalid:
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    resolve_kernel(expression, space)

    def test_kernel_help_expression_examples_compile(self) -> None:
        expressions = KERNEL_TOPIC.details["expression_examples"]
        self.assertIsInstance(expressions, tuple)
        if not isinstance(expressions, tuple):
            self.fail("kernel expression examples must be immutable")

        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertIsInstance(expression, dict)
                if not isinstance(expression, dict):
                    self.fail("kernel expression examples must be JSON objects")
                plan = resolve_kernel(expression, _kernel_space())
                self.assertTrue(plan.expression)


class ModelSelectionTest(unittest.TestCase):
    def test_continuous_uses_single_task_gp(self) -> None:
        train_X, train_Y, bounds = _continuous_data()
        model = fit(train_X, train_Y, bounds=bounds)
        self.assertIsInstance(model, SingleTaskGP)
        self.assertNotIsInstance(model, MixedSingleTaskGP)

    def test_categorical_uses_mixed_single_task_gp(self) -> None:
        train_X, train_Y, bounds = _mixed_data()
        model = fit(train_X, train_Y, cat_dims=[1], bounds=bounds)
        self.assertIsInstance(model, MixedSingleTaskGP)

    def test_explicit_mixed_kernel_uses_single_task_gp_and_predicts(self) -> None:
        train_X, train_Y, bounds = _mixed_data()
        plan = resolve_kernel(
            {
                "op": "product",
                "terms": [
                    {"kernel": "matern", "dimensions": ["x"]},
                    {"kernel": "categorical", "dimensions": ["category"]},
                ],
            },
            Space(
                {
                    "x": Range(0.0, 1.0),
                    "category": Choice(["a", "b", "c"]),
                }
            ),
        )

        model = fit(
            train_X,
            train_Y,
            cat_dims=[1],
            bounds=bounds,
            kernel_plan=plan,
        )
        mean, variance = predict(model, train_X)
        self.assertIsInstance(model, SingleTaskGP)
        self.assertNotIsInstance(model, MixedSingleTaskGP)
        self.assertTrue(bool(torch.isfinite(mean).all()))
        self.assertTrue(bool(torch.isfinite(variance).all()))

    def test_explicit_kernel_ignores_unreferenced_dimension(self) -> None:
        train_X = torch.tensor(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.0],
                [0.5, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ],
            dtype=torch.double,
        )
        train_Y = 2.0 + train_X[:, :1]
        bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
        plan = resolve_kernel(
            {"kernel": "rbf", "dimensions": ["signal"]},
            Space({"signal": Range(0.0, 1.0), "ignored": Range(0.0, 1.0)}),
        )

        model = fit(train_X, train_Y, bounds=bounds, kernel_plan=plan)
        query = torch.tensor([[0.25, 0.0], [0.25, 1.0]], dtype=torch.double)
        mean, variance = predict(model, query)
        self.assertTrue(torch.allclose(mean[0], mean[1]))
        self.assertTrue(torch.allclose(variance[0], variance[1]))


class RaggedModelListTest(unittest.TestCase):
    def test_children_keep_their_own_inputs_and_posterior_order(self) -> None:
        training_data, bounds = _ragged_outcome_data()
        model = fit_model_list(training_data, bounds=bounds)

        self.assertIsInstance(model, ModelListGP)
        self.assertEqual(
            [child.train_inputs[0].shape[0] for child in model.models],
            [5, 8, 4],
        )

        query = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.double)
        posterior = model.posterior(query)
        child_means = torch.cat(
            [child.posterior(query).mean for child in model.models], dim=-1
        )
        self.assertEqual(posterior.mean.shape, (3, 3))
        self.assertEqual(posterior.variance.shape, (3, 3))
        self.assertTrue(bool(torch.isfinite(posterior.mean).all()))
        self.assertTrue(bool(torch.isfinite(posterior.variance).all()))
        self.assertTrue(torch.allclose(posterior.mean, child_means))

    def test_children_use_their_outcome_kernel_plans(self) -> None:
        training_data, bounds = _ragged_outcome_data()
        space = Space({"x": Range(0.0, 1.0)})
        rbf = resolve_kernel(
            {"kernel": "rbf", "dimensions": ["x"]},
            space,
        )
        matern = resolve_kernel(
            {"kernel": "matern", "dimensions": ["x"]},
            space,
        )

        model = fit_model_list(
            training_data[:2],
            bounds=bounds,
            kernel_plans=[rbf, matern],
        )
        first_kernel = model.models[0].covar_module
        second_kernel = model.models[1].covar_module
        self.assertEqual(type(first_kernel).__name__, "ScaleKernel")
        self.assertEqual(type(second_kernel).__name__, "ScaleKernel")
        self.assertEqual(type(first_kernel.base_kernel).__name__, "RBFKernel")
        self.assertEqual(type(second_kernel.base_kernel).__name__, "MaternKernel")

    def test_kernel_plan_count_must_match_outcomes(self) -> None:
        training_data, bounds = _ragged_outcome_data()
        with self.assertRaisesRegex(ValueError, "one entry per outcome"):
            fit_model_list(training_data, bounds=bounds, kernel_plans=[])


class NormalizeAttachedTest(unittest.TestCase):
    def test_input_transform_is_normalize_with_fixed_current_bounds(self) -> None:
        train_X, train_Y, bounds = _continuous_data()
        model = fit(train_X, train_Y, bounds=bounds)
        self.assertIsInstance(model.input_transform, Normalize)
        # bounds are fixed (not learned) at exactly what we passed
        self.assertFalse(model.input_transform.learn_bounds)
        self.assertTrue(torch.allclose(model.input_transform.bounds, bounds))


class CrashConditioningTest(unittest.TestCase):
    def test_pessimistic_values_for_minimization_apply_both_bounds(self) -> None:
        actual = pessimistic_crash_outcomes(
            mean=torch.tensor([[-10.0], [5.0], [20.0]], dtype=torch.double),
            std=torch.ones(3, 1, dtype=torch.double),
            successful_Y=torch.tensor([[0.0], [10.0]], dtype=torch.double),
            minimize=True,
        )

        self.assertTrue(
            torch.equal(
                actual,
                torch.tensor([[2.0], [7.0], [10.0]], dtype=torch.double),
            )
        )

    def test_pessimistic_values_for_maximization_reverse_direction(self) -> None:
        actual = pessimistic_crash_outcomes(
            mean=torch.tensor([[20.0], [5.0], [-10.0]], dtype=torch.double),
            std=torch.ones(3, 1, dtype=torch.double),
            successful_Y=torch.tensor([[0.0], [10.0]], dtype=torch.double),
            minimize=False,
        )

        self.assertTrue(
            torch.equal(
                actual,
                torch.tensor([[8.0], [3.0], [0.0]], dtype=torch.double),
            )
        )

    def test_conditioning_preserves_success_only_hyperparameters(self) -> None:
        train_X, train_Y, bounds = _continuous_data()
        model = fit(train_X, train_Y, bounds=bounds)
        parameters = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        crash_X = torch.tensor([[0.35], [0.65]], dtype=torch.double)

        conditioned = condition_on_crashes(
            model,
            crash_X,
            train_Y,
            minimize=True,
        )

        self.assertEqual(model.train_inputs[0].shape[0], train_X.shape[0])
        self.assertEqual(
            conditioned.train_inputs[0].shape[0], train_X.shape[0] + crash_X.shape[0]
        )
        self.assertEqual(parameters.keys(), dict(conditioned.named_parameters()).keys())
        for name, parameter in conditioned.named_parameters():
            self.assertTrue(torch.equal(parameter.detach(), parameters[name]))
        posterior = conditioned.posterior(crash_X)
        self.assertTrue(bool(torch.isfinite(posterior.mean).all()))
        self.assertTrue(bool(torch.isfinite(posterior.variance).all()))


class PredictTest(unittest.TestCase):
    def test_predict_shapes(self) -> None:
        train_X, train_Y, bounds = _continuous_data()
        model = fit(train_X, train_Y, bounds=bounds)
        mean, variance = predict(model, train_X)
        self.assertEqual(mean.shape, (7, 1))
        self.assertEqual(variance.shape, (7, 1))
        self.assertTrue(bool((variance > 0).all()))

    def test_predict_returns_original_units(self) -> None:
        # If the outcome transform weren't un-applied, means would sit near 0,
        # not near the ~100 training range.
        train_X, train_Y, bounds = _continuous_data()
        model = fit(train_X, train_Y, bounds=bounds)
        mean, _ = predict(model, train_X)
        self.assertTrue(bool((mean > 90.0).all()))
        self.assertTrue(bool((mean < 120.0).all()))

    def test_predict_tracks_trend(self) -> None:
        train_X, train_Y, bounds = _continuous_data()
        model = fit(train_X, train_Y, bounds=bounds)
        query = torch.tensor([[0.1], [0.9]], dtype=torch.double)
        mean, _ = predict(model, query)
        self.assertGreater(mean[1].item(), mean[0].item())

    def test_predict_mixed_path(self) -> None:
        train_X, train_Y, bounds = _mixed_data()
        model = fit(train_X, train_Y, cat_dims=[1], bounds=bounds)
        mean, variance = predict(model, train_X)
        self.assertEqual(mean.shape, (6, 1))
        self.assertTrue(bool((variance > 0).all()))
