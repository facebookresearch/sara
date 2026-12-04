# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Model diagnostics for the agent — GP hyperparameters, cross-validation R², and
Sobol sensitivity.

Reimplemented tensor-native; Ax (``cross_validation`` / ``ax_parameter_sens``) is
the reference, not a runtime dependency. CV uses BoTorch's efficient closed-form
LOO (no refit); sensitivity is a first-order Saltelli estimator on the GP
posterior mean, signed by the mean gradient (Ax's scheme).
"""

from __future__ import annotations

import torch
from botorch.cross_validation import loo_cv
from botorch.models.model import Model
from torch import Tensor


def hyperparameters(model: Model) -> dict[str, object]:
    """Interpretable GP hyperparameters of a single-output model.

    Returns ``noise`` (observation noise), ``outputscale`` (signal variance), and
    ``lengthscales`` (per input dim, in the model's normalized input space — small
    lengthscale ⇒ the output varies fast in that dim). Keys are omitted when the
    kernel doesn't expose them (e.g. some mixed kernels).
    """
    out: dict[str, object] = {}
    likelihood = getattr(model, "likelihood", None)
    noise = getattr(likelihood, "noise", None)
    if noise is not None:
        out["noise"] = float(noise.detach().mean())
    covar = getattr(model, "covar_module", None)
    if covar is not None:
        # Modern SingleTaskGP uses a dim-scaled-prior kernel with no ScaleKernel,
        # so outputscale may be absent — report it only when present.
        outputscale = getattr(covar, "outputscale", None)
        if outputscale is not None:
            out["outputscale"] = float(outputscale.detach())
        base = getattr(covar, "base_kernel", covar)
        lengthscale = getattr(base, "lengthscale", None)
        if lengthscale is not None:
            out["lengthscales"] = [float(v) for v in lengthscale.detach().flatten()]
        components = _kernel_components(covar)
        if components:
            out["kernel_components"] = components
    return out


def _kernel_components(kernel: object) -> list[dict[str, object]]:
    """Lengthscales and active dimensions for every composite-kernel leaf."""
    base = getattr(kernel, "base_kernel", None)
    if base is not None:
        components = _kernel_components(base)
        outputscale = getattr(kernel, "outputscale", None)
        if outputscale is not None and len(components) == 1:
            components[0]["outputscale"] = float(outputscale.detach())
        return components
    children = getattr(kernel, "kernels", None)
    if children is not None:
        result: list[dict[str, object]] = []
        for child in children:
            result.extend(_kernel_components(child))
        return result
    lengthscale = getattr(kernel, "lengthscale", None)
    if lengthscale is None:
        return []
    values = [float(value) for value in lengthscale.detach().flatten()]
    active_dims = getattr(kernel, "active_dims", None)
    dimensions = (
        [int(index) for index in active_dims.tolist()]
        if active_dims is not None
        else list(range(len(values)))
    )
    return [
        {
            "kernel": type(kernel).__name__,
            "active_dims": dimensions,
            "lengthscales": values,
        }
    ]


def cv_r2(model: Model) -> float:
    """Leave-one-out cross-validation R² (coefficient of determination).

    Uses BoTorch's efficient closed-form LOO (O(n³), no refit; hyperparameters
    held fixed). R² = 1 − SS_res / SS_tot on the held-out predictive means.
    1.0 is perfect; 0.0 is no better than predicting the mean; negative is worse.
    """
    res = loo_cv(model, observation_noise=False)
    pred = res.posterior.mean.detach().flatten()
    obs = res.observed_Y.detach().flatten()
    ss_res = torch.sum((obs - pred) ** 2)
    ss_tot = torch.sum((obs - obs.mean()) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def sobol_sensitivity(
    model: Model,
    bounds: Tensor,
    *,
    num_samples: int = 1024,
    signed: bool = True,
    seed: int = 0,
) -> list[float]:
    """First-order Sobol sensitivity of the posterior mean, per input dim.

    The Saltelli estimator over ``bounds`` (the model-input domain); each index is
    the fraction of output variance explained by that dim alone. With ``signed``,
    the magnitude is signed by the mean posterior-mean gradient, so the sign shows
    direction of effect (Ax's ``ax_parameter_sens`` scheme). Indices are clamped
    at 0 before signing (the MC estimator can dip slightly negative).
    """
    d = int(bounds.shape[-1])
    lower, span = bounds[0], bounds[1] - bounds[0]
    gen = torch.Generator().manual_seed(seed)
    a = lower + span * torch.rand(num_samples, d, generator=gen, dtype=torch.double)
    b = lower + span * torch.rand(num_samples, d, generator=gen, dtype=torch.double)

    def f(x: Tensor) -> Tensor:
        with torch.no_grad():
            chunks = [model.posterior(c).mean.squeeze(-1) for c in x.split(4096)]
        return torch.cat(chunks)

    f_a, f_b = f(a), f(b)
    total_var = torch.cat([f_a, f_b]).var() + 1e-12
    indices: list[float] = []
    for i in range(d):
        ab = a.clone()
        ab[:, i] = b[:, i]
        first_order = float((f_b * (f(ab) - f_a)).mean() / total_var)
        indices.append(max(0.0, first_order))

    if signed:
        x_grad = a.clone().requires_grad_(True)
        grad = torch.autograd.grad(model.posterior(x_grad).mean.sum(), x_grad)[0]
        signs = torch.sign(grad.mean(dim=0)).tolist()
        indices = [m * (s if s != 0.0 else 1.0) for m, s in zip(indices, signs)]
    return indices
