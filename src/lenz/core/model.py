# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Stateless GP fitting — pure function of (encoded X, Y, model config).

Picks ``SingleTaskGP`` when the space has no unordered categoricals and
``MixedSingleTaskGP`` (with a ``CategoricalKernel`` over ``cat_dims``) when it
does. An explicit resolved kernel plan instead builds a ``SingleTaskGP`` with
that covariance module. Input normalization is ours — a BoTorch ``Normalize``
over the continuous dims, fed the *current* model bounds each fit (the mutability
rule; bounds are fixed, not learned). Outcome ``Standardize`` is applied
explicitly so the posterior comes back in original metric units.

``fit_model_list`` builds a ``ModelListGP`` (one independent GP per outcome) from
an ordered list of per-outcome datasets. Each child may have different training
inputs; the list order defines the posterior output order.
"""

from __future__ import annotations

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP, ModelListGP, SingleTaskGP
from botorch.models.model import Model
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood, SumMarginalLogLikelihood
from lenz.core.kernel import ResolvedKernelPlan
from torch import Tensor


CRASH_CONSTRAINT_GAMMA = 2.0


def _build_single(
    train_X: Tensor,
    train_Y: Tensor,
    cat_dims: list[int],
    bounds: Tensor | None,
    kernel_plan: ResolvedKernelPlan | None = None,
) -> Model:
    """An unfit single-output GP with our input Normalize + outcome Standardize."""
    d = train_X.shape[-1]
    cont_dims = [i for i in range(d) if i not in cat_dims]
    input_transform = (
        Normalize(d=d, indices=cont_dims, bounds=bounds)
        if bounds is not None and cont_dims
        else None
    )
    outcome_transform = Standardize(m=1)
    if kernel_plan is not None:
        return SingleTaskGP(
            train_X,
            train_Y,
            covar_module=kernel_plan.build(),
            input_transform=input_transform,
            outcome_transform=outcome_transform,
        )
    if cat_dims:
        return MixedSingleTaskGP(
            train_X,
            train_Y,
            cat_dims=cat_dims,
            input_transform=input_transform,
            outcome_transform=outcome_transform,
        )
    return SingleTaskGP(
        train_X,
        train_Y,
        input_transform=input_transform,
        outcome_transform=outcome_transform,
    )


def fit(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    cat_dims: list[int] | None = None,
    bounds: Tensor | None = None,
    kernel_plan: ResolvedKernelPlan | None = None,
) -> Model:
    """Fit a single-output GP (SingleTaskGP, or MixedSingleTaskGP if ``cat_dims``).

    ``bounds`` (2, d) is the current input-Normalize domain; ``train_Y`` is (n, 1).
    """
    model = _build_single(
        train_X,
        train_Y,
        cat_dims or [],
        bounds,
        kernel_plan,
    )
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def crash_virtual_outcomes(
    model: Model,
    crash_X: Tensor,
    successful_Y: Tensor,
    *,
    minimize: bool,
    gamma: float = CRASH_CONSTRAINT_GAMMA,
) -> Tensor:
    """Return Stenger-style pessimistic outcomes in original metric units."""
    if successful_Y.numel() == 0:
        raise ValueError("crash conditioning needs successful objective values")
    if gamma < 0:
        raise ValueError("crash conditioning gamma must be non-negative")
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(crash_X)
        return pessimistic_crash_outcomes(
            posterior.mean,
            posterior.variance.clamp_min(0).sqrt(),
            successful_Y,
            minimize=minimize,
            gamma=gamma,
        )


def pessimistic_crash_outcomes(
    mean: Tensor,
    std: Tensor,
    successful_Y: Tensor,
    *,
    minimize: bool,
    gamma: float = CRASH_CONSTRAINT_GAMMA,
) -> Tensor:
    """Apply the bounded pessimistic crash heuristic to posterior moments.

    Stenger, David, and Dirk Abel. "Benchmark of bayesian optimization and
    metaheuristics for control engineering tuning problems with crash
    constraints." arXiv preprint arXiv:2211.02571 (2022).
    """
    if successful_Y.numel() == 0:
        raise ValueError("crash conditioning needs successful objective values")
    if gamma < 0:
        raise ValueError("crash conditioning gamma must be non-negative")
    if minimize:
        best = successful_Y.min()
        worst = successful_Y.max()
        return torch.minimum(torch.maximum(mean, best) + gamma * std, worst)
    best = successful_Y.max()
    worst = successful_Y.min()
    return torch.maximum(torch.minimum(mean, best) - gamma * std, worst)


def condition_on_crashes(
    model: Model,
    crash_X: Tensor,
    successful_Y: Tensor,
    *,
    minimize: bool,
) -> Model:
    """Condition a success-only GP on derived crash outcomes without refitting."""
    if crash_X.shape[0] == 0:
        return model
    virtual_Y = crash_virtual_outcomes(
        model,
        crash_X,
        successful_Y,
        minimize=minimize,
    )
    return model.condition_on_observations(X=crash_X, Y=virtual_Y)


def fit_model_list(
    training_data: list[tuple[Tensor, Tensor]],
    *,
    cat_dims: list[int] | None = None,
    bounds: Tensor | None = None,
    kernel_plans: list[ResolvedKernelPlan | None] | None = None,
) -> ModelListGP:
    """Fit independent child GPs from ordered per-outcome ``(X, Y)`` datasets.

    Each ``Y`` has shape ``(n, 1)`` and may use a different ``X`` row count. The
    dataset order is preserved as the ``ModelListGP`` posterior output order.
    """
    cat_dims = cat_dims or []
    if kernel_plans is None:
        kernel_plans = [None] * len(training_data)
    if len(kernel_plans) != len(training_data):
        raise ValueError(
            "kernel_plans must have one entry per outcome dataset: "
            f"got {len(kernel_plans)} plans for {len(training_data)} datasets"
        )
    models = [
        _build_single(train_X, train_Y, cat_dims, bounds, kernel_plan)
        for (train_X, train_Y), kernel_plan in zip(training_data, kernel_plans)
    ]
    model_list = ModelListGP(*models)
    fit_gpytorch_mll(SumMarginalLogLikelihood(model_list.likelihood, model_list))
    return model_list
