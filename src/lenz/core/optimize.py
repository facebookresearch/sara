# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Acquisition optimization — dispatch by space composition (design R2).

- all-continuous → ``optimize_acqf``
- continuous + a *small* discrete product → ``optimize_acqf_mixed`` over the
  enumerated ``fixed_features_list``
- product over the cap → ``optimize_acqf_mixed_alternating`` (dim→levels, no
  cartesian blow-up); the cap is logged, never silently truncated
- all-discrete & small → ``optimize_acqf_discrete``; all-discrete & large →
  alternating

Defaults mirror Ax's Modular-BoTorch path (num_restarts/raw_samples/batch limits)
and turn on **sequential greedy** by default: for a q-batch each point is chosen
conditioned on the previous picks (fantasies), so batches come back diverse
rather than collapsed. Sequential is a no-op at q=1.

Returns ``(candidates, acq_values)`` with candidates in MODEL-encoded units.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.optim import (
    optimize_acqf,
    optimize_acqf_discrete,
    optimize_acqf_mixed,
    optimize_acqf_mixed_alternating,
)
from torch import Tensor

logger: logging.Logger = logging.getLogger(__name__)

# Conservative acquisition-optimizer defaults for low-dimensional problems.
_NUM_RESTARTS = 20
_RAW_SAMPLES = 1024
_BATCH_LIMIT = 20
_INIT_BATCH_LIMIT = 32


def _default_options() -> dict[str, int]:
    return {"batch_limit": _BATCH_LIMIT, "init_batch_limit": _INIT_BATCH_LIMIT}


@dataclass
class Ellipsoid:
    """An axis-aligned ellipsoidal trust region over a subset of (continuous)
    dimensions, in model-encoded units. Feasible where
    ``sum(((x[dims] - center[dims]) / radius) ** 2) <= 1``.

    ``center`` is the full-``d`` incumbent encoding — both the ellipsoid center on
    ``dims`` and the initial-condition base for the unconstrained dims. ``radius``
    holds one model-unit semi-axis per constrained dim, aligned with ``dims``.
    """

    dims: list[int]
    center: Tensor  # (d,)
    radius: Tensor  # (len(dims),)

    def constraint(self) -> Callable[[Tensor], Tensor]:
        """The intra-point nonlinear constraint BoTorch feeds SLSQP: ``g(x) >= 0``
        inside the ellipsoid, taking a ``(d,)`` tensor and staying torch-
        differentiable (autograd supplies the gradient)."""
        idx = torch.tensor(self.dims, dtype=torch.long)
        center = self.center.index_select(0, idx)
        radius = self.radius

        def g(x: Tensor) -> Tensor:
            return 1.0 - (((x.index_select(0, idx) - center) / radius) ** 2).sum()

        return g

    def initial_conditions(self, bounds: Tensor, num_restarts: int, q: int) -> Tensor:
        """``num_restarts x q x d`` starting points, each strictly inside the
        ellipsoid (BoTorch validates IC feasibility and raises otherwise). The
        first restart is the incumbent itself — always feasible — so there is at
        least one valid IC even if the box clips the sampled points."""
        d = int(self.center.shape[0])
        k = len(self.dims)
        idx = torch.tensor(self.dims, dtype=torch.long)
        ics = self.center.expand(num_restarts, q, d).clone()
        # uniform in the unit ball: a direction on the sphere, radius drawn u**(1/k).
        z = torch.randn(num_restarts * q, k, dtype=self.center.dtype)
        z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
        u = torch.rand(num_restarts * q, 1, dtype=self.center.dtype) ** (1.0 / k)
        offset = (self.radius * z * u).reshape(num_restarts, q, k)
        ics[:, :, idx] = self.center.index_select(0, idx) + offset
        ics[0] = self.center.expand(q, d).clone()
        # clamp into the box; clamping is inward, so it preserves ellipse feasibility.
        return torch.min(torch.max(ics, bounds[0]), bounds[1])

    def ic_generator(self) -> Callable[..., Tensor]:
        """A BoTorch ``ic_generator`` yielding ellipsoid-feasible initial conditions
        — required (instead of ``batch_initial_conditions``) on the sequential-greedy
        path, which rejects explicit ICs. BoTorch never forwards the nonlinear
        constraint to the IC generator, so the ellipsoid is baked into this closure;
        ``fixed_features`` (the mixed path's pinned dims, which never touch ``g``'s
        free dims) are applied so each combo's ICs stay valid. Returns
        ``num_restarts x q x d``."""

        def generate(
            bounds: Tensor,
            q: int,
            num_restarts: int,
            fixed_features: dict[int, float] | None = None,
            **kwargs: object,
        ) -> Tensor:
            ics = self.initial_conditions(bounds, num_restarts, q)
            for col, value in (fixed_features or {}).items():
                ics[..., col] = value
            return ics

        return generate


def optimize(
    acqf: AcquisitionFunction,
    bounds: Tensor,
    *,
    discrete_levels: dict[int, list[float]] | None = None,
    cat_dims: list[int] | None = None,
    q: int = 1,
    num_restarts: int = _NUM_RESTARTS,
    raw_samples: int = _RAW_SAMPLES,
    max_combinations: int = 64,
    ellipsoid: "Ellipsoid | None" = None,
    sequential: bool = True,
    options: dict[str, int] | None = None,
) -> tuple[Tensor, Tensor]:
    """Optimize ``acqf`` over ``bounds``, dispatching by space composition.

    All-continuous → ``optimize_acqf``; continuous + small discrete product →
    ``optimize_acqf_mixed``; over the cap → alternating; all-discrete → enumerate.
    Returns ``(candidates, acq_values)`` in model-encoded units. ``sequential``
    enables fantasy batching for ``q > 1``.
    """
    discrete_levels = discrete_levels or {}
    cat_dims = cat_dims or []
    options = dict(options) if options is not None else _default_options()
    d = int(bounds.shape[-1])

    if ellipsoid is not None and ellipsoid.dims:
        product = (
            math.prod(len(v) for v in discrete_levels.values())
            if discrete_levels
            else 1
        )
        all_discrete = len(discrete_levels) == d
        if (not discrete_levels) or (not all_discrete and product <= max_combinations):
            return _optimize_ellipsoid(
                acqf, bounds, ellipsoid, discrete_levels, q, num_restarts
            )
        logger.info(
            "ellipsoid --around unsupported for this space composition "
            "(all-discrete or product %d > cap %d); using the box instead",
            product,
            max_combinations,
        )

    if not discrete_levels:
        cand, val = optimize_acqf(
            acqf,
            bounds=bounds,
            q=q,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options=options,
            sequential=sequential and q > 1,  # greedy fantasy batch; no-op at q=1
        )
        return cand, val

    product = math.prod(len(v) for v in discrete_levels.values())
    all_discrete = len(discrete_levels) == d

    if all_discrete:
        if product <= max_combinations:
            choices = _enumerate(discrete_levels, d)
            return optimize_acqf_discrete(acqf, q=q, choices=choices)
        logger.info(
            "discrete product %d exceeds cap %d; using alternating search",
            product,
            max_combinations,
        )
        return _alternating(
            acqf,
            bounds,
            discrete_levels,
            cat_dims,
            q,
            num_restarts,
            raw_samples,
            options,
        )

    # mixed: some continuous, some discrete
    if product <= max_combinations:
        cand, val = optimize_acqf_mixed(
            acqf,
            bounds=bounds,
            q=q,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options=options,
            fixed_features_list=_fixed_features_list(discrete_levels),
        )
        return cand, val

    logger.info(
        "discrete product %d exceeds cap %d; using alternating search",
        product,
        max_combinations,
    )
    return _alternating(
        acqf, bounds, discrete_levels, cat_dims, q, num_restarts, raw_samples, options
    )


def _optimize_ellipsoid(
    acqf: AcquisitionFunction,
    bounds: Tensor,
    ellipsoid: "Ellipsoid",
    discrete_levels: dict[int, list[float]],
    q: int,
    num_restarts: int,
) -> tuple[Tensor, Tensor]:
    """Optimize ``acqf`` over the box ``bounds`` intersected with an axis-aligned
    ellipsoid, expressed as one intra-point nonlinear inequality constraint. q>1
    uses sequential-greedy batching (matching the box's default) — that path rejects
    ``batch_initial_conditions``, so feasible ICs come from an ``ic_generator``
    closure instead. The inner solver is SLSQP with ``batch_limit=1`` (BoTorch sets
    this). All-continuous -> ``optimize_acqf`` (``sequential`` triggers the greedy
    fantasy loop at q>1); continuous + a small discrete product ->
    ``optimize_acqf_mixed`` (its own q>1 greedy loop; the constraint spans only the
    continuous dims, so the generator's ICs are feasible for every fixed-feature
    combo)."""
    nlc = [(ellipsoid.constraint(), True)]
    ic_gen = ellipsoid.ic_generator()
    if not discrete_levels:
        return optimize_acqf(
            acqf,
            bounds=bounds,
            q=q,
            num_restarts=num_restarts,
            raw_samples=num_restarts,
            nonlinear_inequality_constraints=nlc,
            ic_generator=ic_gen,
            sequential=q > 1,
        )
    return optimize_acqf_mixed(
        acqf,
        bounds=bounds,
        q=q,
        num_restarts=num_restarts,
        raw_samples=num_restarts,
        fixed_features_list=_fixed_features_list(discrete_levels),
        nonlinear_inequality_constraints=nlc,
        ic_generator=ic_gen,
    )


def _fixed_features_list(
    discrete_levels: dict[int, list[float]],
) -> list[dict[int, float]]:
    """Cartesian product of the discrete levels as enumerated fixed-feature dicts."""
    dims = sorted(discrete_levels)
    combos = itertools.product(*(discrete_levels[dim] for dim in dims))
    return [dict(zip(dims, combo)) for combo in combos]


def _enumerate(discrete_levels: dict[int, list[float]], d: int) -> Tensor:
    """All-discrete grid as a (num_combos, d) choices tensor."""
    dims = sorted(discrete_levels)
    rows = [
        [combo[dims.index(j)] for j in range(d)]
        for combo in itertools.product(*(discrete_levels[dim] for dim in dims))
    ]
    return torch.tensor(rows, dtype=torch.double)


def _alternating(
    acqf: AcquisitionFunction,
    bounds: Tensor,
    discrete_levels: dict[int, list[float]],
    cat_dims: list[int],
    q: int,
    num_restarts: int,
    raw_samples: int,
    options: dict[str, int],
) -> tuple[Tensor, Tensor]:
    cat_set = set(cat_dims)
    discrete_dims = {
        dim: levels for dim, levels in discrete_levels.items() if dim not in cat_set
    }
    cat_map = {dim: levels for dim, levels in discrete_levels.items() if dim in cat_set}
    cand, val = optimize_acqf_mixed_alternating(
        acqf,
        bounds=bounds,
        discrete_dims=discrete_dims or None,
        cat_dims=cat_map or None,
        q=q,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        options=options,
    )
    if val is None:
        val = torch.zeros(cand.shape[:-1], dtype=cand.dtype)
    return cand, val
