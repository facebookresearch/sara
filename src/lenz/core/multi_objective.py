# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Pure multi-objective geometry — the maximization-frame transform, the
non-dominated (Pareto) mask, reference-point inference, and hypervolume.

These are stateless tensor functions, deliberately split from acquisition and
Frame so the MOO machinery is testable without a GP fit. BoTorch's hypervolume
tooling assumes **maximization**, so the single convention here is: callers first
map their objectives into a maximization frame (negate the ones to minimize) via
``maximization_objective_Y``, and everything downstream — mask, ref point,
hypervolume — operates in that frame.
"""

from __future__ import annotations

import torch
from botorch.utils.multi_objective.box_decompositions.dominated import (
    DominatedPartitioning,
)
from botorch.utils.multi_objective.hypervolume import infer_reference_point
from botorch.utils.multi_objective.pareto import is_non_dominated
from torch import Tensor


def maximization_objective_Y(
    Y: Tensor, indices: list[int], signs: list[float]
) -> Tensor:
    """Project a multi-output ``Y`` onto its objective columns in the maximization
    frame.

    ``indices`` selects the objective columns out of the full model-output matrix
    (objectives may be interleaved with constraint outputs); ``signs`` is ``+1``
    for an objective to maximize and ``-1`` for one to minimize. The result has
    one column per objective, all "bigger is better".
    """
    sub = Y[..., indices]
    weights = torch.tensor(signs, dtype=Y.dtype, device=Y.device)
    return sub * weights


def pareto_mask(obj_Y_max: Tensor) -> Tensor:
    """Boolean mask of the non-dominated rows of ``obj_Y_max`` (maximization
    frame): ``True`` where the point is Pareto-optimal among the given set."""
    if obj_Y_max.shape[0] == 0:
        return torch.zeros(0, dtype=torch.bool, device=obj_Y_max.device)
    return is_non_dominated(obj_Y_max)


def infer_ref_point(obj_Y_max: Tensor) -> Tensor:
    """Infer a hypervolume reference point from observed objectives (maximization
    frame).

    Wraps BoTorch's ``infer_reference_point``, which places the reference just
    below the nadir of the Pareto front so the dominated hypervolume is positive.
    The front is extracted first; if every point is dominated/degenerate, all
    points are used.
    """
    front = obj_Y_max[pareto_mask(obj_Y_max)]
    if front.shape[0] == 0:
        front = obj_Y_max
    return infer_reference_point(front)


def hypervolume(ref_point: Tensor, obj_Y_max: Tensor) -> float:
    """Dominated hypervolume of ``obj_Y_max`` (maximization frame) w.r.t.
    ``ref_point``.

    The non-dominated front is computed internally, so passing dominated points
    does not change the result. Returns ``0.0`` for an empty set. Use a *fixed*
    reference point (e.g. a benchmark's known ref point) when tracking HV over
    iterations so the curve is comparable across steps.
    """
    if obj_Y_max.shape[0] == 0:
        return 0.0
    partitioning = DominatedPartitioning(ref_point=ref_point, Y=obj_Y_max)
    return float(partitioning.compute_hypervolume().item())
