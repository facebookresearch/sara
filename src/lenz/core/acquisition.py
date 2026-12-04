# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Acquisition-function construction (LogEI, LogNEI, qPI, UCB, qMES, and qJES).

Explicit name→class mapping (``get_acqf_classes``) — no decorators or import-side
effects. The caller hands the empirical acquisition
baseline ``(X_baseline, y_train)``; ``build_acqf`` derives ``best_f`` (the
incumbent) from it. GP training inputs remain encapsulated by the model. Objective
direction rides the ``maximize`` flag.

A q-batch (``q > 1``) or any pending trials (``X_pending``) switch to the
Monte-Carlo q-variant — the only path that accepts ``X_pending`` (design R5).
Minimization there is handled with a sign-flipping ``LinearMCObjective`` so a
single "best_f = incumbent in original units" convention holds across both paths.

Two BoTorch realities shape the dispatch:
- ``lognei`` is ALWAYS the MC ``qLogNoisyExpectedImprovement``. The analytic
  ``LogNoisyExpectedImprovement`` only supports fixed-observation-noise GPs; ours
  infer noise, so the analytic path raises. qLogNEI works at any q.
- ``qpi`` always uses ``qProbabilityOfImprovement``, including when q=1, so its
  output is consistently a probability rather than a mix of probability and
  log-probability.

**Constraints (multi-output).** With outcome constraints the model is a
``ModelListGP`` (objective at output 0, constraints after). ``build_constrained_acqf``
runs a two-phase scheme: no feasible observation yet → ``qLogProbabilityOfFeasibility``
(push toward feasibility); once feasible → the constrained MC improvement acqf
(``lognei`` → constrained qLogNEI; ``logei`` → constrained qLogEI). Constraint
callables map posterior samples to "feasible when < 0".
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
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
from botorch.acquisition.multi_objective.objective import WeightedMCMultiOutputObjective
from botorch.acquisition.objective import (
    LinearMCObjective,
    ScalarizedPosteriorTransform,
)
from botorch.acquisition.utils import get_optimal_samples
from botorch.models.model import Model
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    NondominatedPartitioning,
)
from botorch.utils.sampling import draw_sobol_samples
from lenz.acquisition_contract import MULTI_OBJECTIVE_ACQFS
from lenz.types import Constraint
from torch import Tensor

# Feasibility-probability estimation (a reading surface, not optimization): a
# fixed-seed QMC sampler so repeated predict/score calls return the same number.
_POF_SAMPLES = 512
_POF_SEED = 0

# qMES discretizes the domain with a Sobol candidate set to sample the max-value
# distribution. 1024 points is the BoTorch-tutorial default and ample for our dims;
# a fixed seed keeps the discretization stable across calls (the max-value/Gumbel
# sampling inside qMES is still stochastic).
_MES_CANDIDATE_SET_SIZE = 1024
_MES_CANDIDATE_SEED = 0

# qJES samples this many model optima (x*, f*) to estimate the joint input-output
# entropy. More optima = lower-variance MI at higher cost; 16 is a reasonable middle
# for our low dims.
_JES_NUM_OPTIMA = 16


def get_acqf_classes() -> dict[str, type[AcquisitionFunction]]:
    """Explicit name→analytic-class mapping (the q-variants are picked in
    ``build_acqf`` when batching / pending). No registry side effects."""
    return {
        "logei": LogExpectedImprovement,
        "lognei": qLogNoisyExpectedImprovement,  # MC-only (see module doc)
        "qpi": qProbabilityOfImprovement,
        "ucb": UpperConfidenceBound,
        "qmes": qMaxValueEntropy,  # MC entropy search; needs a candidate set
        "qjes": qJointEntropySearch,  # joint entropy search; needs sampled optima
    }


def build_acqf(
    model: Model,
    name: str,
    *,
    X_baseline: Tensor,
    y_train: Tensor,
    beta: float = 2.0,
    maximize: bool = True,
    x_pending: Tensor | None = None,
    q: int = 1,
    bounds: Tensor | None = None,
) -> AcquisitionFunction:
    """Build an (unconstrained) acquisition function by name.

    ``X_baseline`` contains empirical objective evaluations, independently of the
    model's training inputs. ``best_f`` is derived from ``y_train`` (and the
    ``maximize`` flag). q=1 with no pending → the analytic acqf; ``q > 1`` or
    ``x_pending`` → the MC q-variant. ``bounds`` (the ``2 x d`` search box) is
    needed by ``qmes`` (Sobol candidate set) and ``qjes`` (sampling the model's
    optima). See ``build_constrained_acqf`` for the constrained path.
    """
    name = name.lower()
    if name not in get_acqf_classes():
        raise ValueError(
            f"unknown acqf '{name}'; available: {sorted(get_acqf_classes())}"
        )
    if name == "qmes":
        # Max-value Entropy Search: mutual information between a point and the
        # objective's optimum. It discretizes the domain with a Sobol candidate set
        # to sample the max-value distribution, and handles direction natively
        # (``maximize``) — so it needs neither ``best_f`` nor the MC sign-flip
        # objective. A q-batch is taken by the optimizer's sequential-greedy
        # fantasies (via ``x_pending``); ``num_fantasies`` is ignored when pending
        # is empty.
        if bounds is None:
            raise ValueError("qmes needs bounds to draw its candidate set")
        candidate_set = draw_sobol_samples(
            bounds=bounds, n=_MES_CANDIDATE_SET_SIZE, q=1, seed=_MES_CANDIDATE_SEED
        ).squeeze(1)
        return qMaxValueEntropy(
            model, candidate_set, maximize=maximize, X_pending=x_pending
        )
    if name == "qjes":
        # Joint Entropy Search: mutual information between a point and the optimal
        # (input, output) pair. It samples the model's optima (x*, f*) over the search
        # box; there is no ``maximize`` flag, so minimization rides a sign-flipping
        # ScalarizedPosteriorTransform on both the optima sampling and the acqf. A
        # q-batch is taken by the optimizer's sequential-greedy fantasies.
        if bounds is None:
            raise ValueError("qjes needs bounds to sample the optimum")
        pt = (
            None
            if maximize
            else ScalarizedPosteriorTransform(
                weights=torch.tensor([-1.0], dtype=torch.double)
            )
        )
        optimal_inputs, optimal_outputs = get_optimal_samples(
            model, bounds=bounds, num_optima=_JES_NUM_OPTIMA, posterior_transform=pt
        )
        return qJointEntropySearch(
            model,
            optimal_inputs,
            optimal_outputs,
            posterior_transform=pt,
            X_pending=x_pending,
        )
    best_f = y_train.max() if maximize else y_train.min()
    batch = q > 1 or x_pending is not None
    objective, adj_best_f = _mc_direction(maximize, best_f)

    if name == "logei":
        if not batch:
            return LogExpectedImprovement(model, best_f=best_f, maximize=maximize)
        return qLogExpectedImprovement(
            model, best_f=adj_best_f, X_pending=x_pending, objective=objective
        )

    if name == "lognei":
        # Always MC: analytic LogNEI needs fixed observation noise (ours is
        # inferred). qLogNEI integrates over the posterior at the observed inputs
        # and owns its own incumbent, so best_f is not passed; direction rides
        # the objective.
        return qLogNoisyExpectedImprovement(
            model, X_baseline=X_baseline, X_pending=x_pending, objective=objective
        )

    if name == "qpi":
        return qProbabilityOfImprovement(
            model, best_f=adj_best_f, X_pending=x_pending, objective=objective
        )

    # name == "ucb"
    if not batch:
        return UpperConfidenceBound(model, beta=beta, maximize=maximize)
    return qUpperConfidenceBound(
        model, beta=beta, X_pending=x_pending, objective=objective
    )


def constraint_callables(
    constraints: list[Constraint], index_of: dict[str, int]
) -> list[Callable[[Tensor], Tensor]]:
    """BoTorch constraint callables (feasible when ``< 0``) from bound-form specs.

    ``index_of`` maps a metric name to its model-output index. ``y <= upper`` →
    ``Z[...,j] - upper``; ``y >= lower`` → ``lower - Z[...,j]``.
    """
    callables: list[Callable[[Tensor], Tensor]] = []
    for c in constraints:
        j = index_of[c.metric]
        if c.upper is not None:
            callables.append(lambda Z, j=j, u=c.upper: Z[..., j] - u)
        if c.lower is not None:
            callables.append(lambda Z, j=j, lo=c.lower: lo - Z[..., j])
    return callables


def probability_of_feasibility(
    model: Model,
    constraints: list[Callable[[Tensor], Tensor]],
    X: Tensor,
) -> Tensor:
    """Per-point probability that *all* outcome constraints hold at ``X``.

    Reuses ``qLogProbabilityOfFeasibility`` — the same feasibility definition the
    constrained ``suggest`` optimizes — at ``q=1``, so there is a single source of
    truth for "feasible" (sign conventions, output indices, interval bounds all
    handled by the shared constraint callables). ``X`` is ``(n, d)``; returns
    probabilities in ``[0, 1]`` shaped ``(n,)``. A fixed-seed QMC sampler keeps
    the estimate deterministic across calls; the log acqf is exponentiated and
    clamped (the qLog fat-softplus can nudge the log a hair above 0 near p=1)."""
    sampler = SobolQMCNormalSampler(
        sample_shape=torch.Size([_POF_SAMPLES]), seed=_POF_SEED
    )
    acqf = qLogProbabilityOfFeasibility(model, constraints=constraints, sampler=sampler)
    with torch.no_grad():
        log_pof = acqf(X.unsqueeze(-2))  # (n, d) -> (n, q=1, d) -> (n,)
    return log_pof.exp().clamp(max=1.0)


def build_constrained_acqf(
    model: Model,
    name: str,
    *,
    X_baseline: Tensor,
    constraints: list[Callable[[Tensor], Tensor]],
    feasible: bool,
    num_outcomes: int,
    objective_index: int = 0,
    best_f: Tensor | None = None,
    maximize: bool = True,
    x_pending: Tensor | None = None,
) -> AcquisitionFunction:
    """Two-phase constrained acquisition over a multi-output model.

    Until a feasible point is observed, maximize probability of feasibility;
    afterward, a constrained MC improvement acqf (qLogNEI by default, qLogEI for
    ``logei``). ``X_baseline`` contains empirical objective evaluations only; it
    need not equal any child GP's training inputs.
    """
    if not feasible:
        return qLogProbabilityOfFeasibility(
            model, constraints=constraints, X_pending=x_pending
        )
    key = name.lower()
    if key not in ("logei", "lognei"):
        raise ValueError(
            f"unknown constrained improvement acqf '{key}'; "
            "available: ['logei', 'lognei']"
        )
    objective = _objective_selector(objective_index, num_outcomes, maximize)
    if key == "logei":
        if best_f is None:
            raise ValueError("constrained logei needs best_f (best feasible objective)")
        return qLogExpectedImprovement(
            model,
            best_f=best_f,
            constraints=constraints,
            objective=objective,
            X_pending=x_pending,
        )
    # default constrained phase-2: noisy
    return qLogNoisyExpectedImprovement(
        model,
        X_baseline=X_baseline,
        constraints=constraints,
        objective=objective,
        X_pending=x_pending,
    )


def build_moo_acqf(
    model: Model,
    name: str,
    *,
    X_baseline: Tensor,
    ref_point: Tensor,
    objective_indices: list[int],
    objective_signs: list[float],
    num_outcomes: int,
    partition_Y: Tensor | None = None,
    constraints: list[Callable[[Tensor], Tensor]] | None = None,
    x_pending: Tensor | None = None,
) -> AcquisitionFunction:
    """Build a multi-objective (hypervolume-improvement) acquisition function.

    The model is a ``ModelListGP`` whose outputs are the unique metrics
    (objectives first, then any constraint-only metrics). ``objective_indices``
    picks the objective outputs and ``objective_signs`` (+1 maximize, -1 minimize)
    maps them into the maximization frame BoTorch's hypervolume tooling expects;
    ``ref_point`` and ``partition_Y`` must already be in that same frame.

    ``logehvi`` selects qLogEHVI and needs ``partition_Y``, the *feasible*
    observed front, to build the box decomposition. ``lognehvi`` selects the
    noisy default and needs only ``X_baseline``. Outcome ``constraints``
    (feasible when ``< 0``) are passed straight through to the acqf. The caller
    must only pass ``logehvi`` once a feasible point exists (so
    ``partition_Y`` is non-empty); the two-phase scheme lives in ``Frame``.
    """
    key = name.lower()
    available = tuple(name for name in MULTI_OBJECTIVE_ACQFS if name != "sobol")
    if key not in available:
        raise ValueError(
            f"unknown multi-objective acqf '{key}'; available: {list(available)}"
        )
    objective = _multi_objective_selector(objective_indices, objective_signs)
    if key == "logehvi":
        if partition_Y is None:
            raise ValueError(
                "logehvi needs partition_Y (the observed objective front in the "
                "maximization frame); use lognehvi to avoid it"
            )
        partitioning = NondominatedPartitioning(ref_point=ref_point, Y=partition_Y)
        return qLogExpectedHypervolumeImprovement(
            model,
            ref_point=ref_point,
            partitioning=partitioning,
            objective=objective,
            constraints=constraints,
            X_pending=x_pending,
        )
    # lognehvi owns its own partitioning over the posterior at X_baseline.
    return qLogNoisyExpectedHypervolumeImprovement(
        model,
        ref_point=ref_point,
        X_baseline=X_baseline,
        objective=objective,
        constraints=constraints,
        X_pending=x_pending,
        prune_baseline=True,
    )


def _multi_objective_selector(
    indices: list[int], signs: list[float]
) -> WeightedMCMultiOutputObjective:
    """Select the objective outputs from a multi-output posterior and apply the
    direction signs (+1 maximize, -1 minimize) — the maximization-frame map."""
    weights = torch.tensor(signs, dtype=torch.double)
    return WeightedMCMultiOutputObjective(weights=weights, outcomes=list(indices))


def _objective_selector(
    index: int, num_outcomes: int, maximize: bool
) -> LinearMCObjective:
    """Pick the objective output from a multi-output posterior (sign = direction)."""
    weights = torch.zeros(num_outcomes, dtype=torch.double)
    weights[index] = 1.0 if maximize else -1.0
    return LinearMCObjective(weights)


def _mc_direction(
    maximize: bool, best_f: Tensor
) -> tuple[LinearMCObjective | None, Tensor]:
    """Map a maximize/minimize intent onto the MC acqfs, which only maximize.

    For minimization, negate the outcome via a ``LinearMCObjective`` and flip the
    incumbent so the single "best_f = incumbent in original units" convention is
    preserved across the analytic and MC paths.
    """
    if maximize:
        return None, best_f
    objective = LinearMCObjective(torch.tensor([-1.0], dtype=torch.double))
    return objective, -best_f
