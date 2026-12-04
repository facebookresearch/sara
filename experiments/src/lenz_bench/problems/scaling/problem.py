# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Scaling-law toy: a fake LLM trainer as a constrained single-objective problem.

Minimize validation ``logloss`` subject to a compute budget ``flops <= 500``
PFLOP. A Chinchilla-style law makes model size (N) and data (D) genuinely trade
off against both loss and compute, so the FLOPs constraint is a real N-vs-D
allocation problem, not a formality:

    L(N, D) = E + A / N^alpha + B / D^beta   (+ lr / dropout training penalties)
    FLOPs   = 6 * N * D                        (constraint: <= 500 PFLOP)
    N = 12 * n_layers * embedding_dim^2        (transformer parameter count)

Knobs: ``lr`` (log ~[1e-4, 1e-1]), ``embedding_dim`` [64, 1024], ``n_layers``
[2, 32], ``dropout`` [0, 0.5], and ``n_data`` (training tokens D, [1e8, 1e10]).
Bigger N/D lower the loss floor but raise FLOPs; each model also has an optimal
lr (drifting smaller as N grows) and a mild dropout optimum.

Defined as a BoTorch ``ConstrainedSyntheticTestFunction`` so it flows through the
same machinery as every other problem. The optimum is a rough estimate (the
irreducible loss floor E, a lower bound) -- refine later; it only sets the regret
zero-point and orders methods identically regardless.
"""

from __future__ import annotations

import torch
from botorch.test_functions.synthetic import ConstrainedSyntheticTestFunction
from lenz_bench.encoding import Encoding
from lenz_bench.problem import AgentParam, BoTorchProblem
from torch import Tensor

# Chinchilla-flavored constants (approximate; retuned for the toy param ranges).
_E = 1.69  # irreducible loss
_A = 406.0  # parameter-scaling coefficient
_ALPHA = 0.34  # parameter (N) exponent
_B = 410.0  # data-scaling coefficient
_BETA = 0.28  # data (D) exponent
# Training-quality penalties.
_C_LR = 0.6
_LR_REF = 0.01
_N_REF = 1.0e7
_LR_SHIFT = 0.12
_C_DROPOUT = 1.2
_DROPOUT_OPT = 0.1
# Compute budget: flops (in PFLOP = 1e15) must not exceed this.
_FLOPS_BUDGET = 500.0


class ScalingLaw(ConstrainedSyntheticTestFunction):
    """Minimize ``logloss`` s.t. training ``flops <= 500`` PFLOP."""

    dim = 5
    num_constraints = 1
    continuous_inds = [0, 1, 2, 3, 4]  # noqa: RUF012  -- all knobs are continuous
    # lr, embedding_dim, n_layers, dropout, n_data (tokens)
    _bounds = [  # noqa: RUF012
        (1e-4, 1e-1),
        (64.0, 1024.0),
        (2.0, 32.0),
        (0.0, 0.5),
        (1e8, 1e10),
    ]
    _optimal_value = _E  # lower bound (loss floor); rough estimate
    _worst_feasible_value = 10.0  # a bad feasible logloss (infeasible substitute)

    def _params(self, X: Tensor) -> Tensor:
        """Transformer parameter count N = 12 * n_layers * embedding_dim^2."""
        return 12.0 * X[..., 2] * X[..., 1] ** 2

    def _evaluate_true(self, X: Tensor) -> Tensor:
        lr, dropout, n_data = X[..., 0], X[..., 3], X[..., 4]
        n_params = self._params(X)
        loss_floor = _E + _A / n_params**_ALPHA + _B / n_data**_BETA
        lr_opt = _LR_REF * (_N_REF / n_params) ** _LR_SHIFT
        lr_penalty = _C_LR * (torch.log10(lr) - torch.log10(lr_opt)) ** 2
        dropout_penalty = _C_DROPOUT * (dropout - _DROPOUT_OPT) ** 2
        return loss_floor + lr_penalty + dropout_penalty

    def _evaluate_slack_true(self, X: Tensor) -> Tensor:
        # flops (PFLOP) = 6 * N * D / 1e15; feasible slack = budget - flops >= 0.
        flops_pflop = 6.0 * self._params(X) * X[..., 4] / 1e15
        return (_FLOPS_BUDGET - flops_pflop).unsqueeze(-1)


# Prior for the with-prior SARA arm: the parameter meanings, the constraint, and
# the Chinchilla trade-off (kept honest -- it describes structure, not the optimum).
_SCALING_PRIOR = """Tune a neural-network training run to MINIMIZE validation cross-entropy (logloss) under a compute budget.

Parameters:
- lr: learning rate (log-scale). Each model size has an optimal lr that drifts SMALLER as the model grows; missing it by a decade costs a lot of loss.
- embedding_dim, n_layers: set the model size. Parameter count N is roughly 12 * n_layers * embedding_dim^2. Bigger N lowers the loss floor but raises FLOPs.
- dropout: mild regularizer with a shallow optimum around 0.1.
- n_data: training tokens D. More data lowers the loss floor (E + A/N^a + B/D^b) but raises FLOPs.

Constraint: `flops_headroom` = 500 - total training PFLOPs (FLOPs ~ 6*N*D). Keep it >= 0, i.e. total compute <= 500 PFLOP. This forces a real model-size vs data (N vs D) allocation under the budget.

Strategy hint: pick N and D to spend the budget well (Chinchilla-style balance), and set lr near the size-dependent optimum."""

SCALING: BoTorchProblem = BoTorchProblem(
    key="scaling",
    num_trials=100,
    test_problem_class=ScalingLaw,
    lower_is_better=True,
    baseline_value=6.0,
    encodings=(Encoding.NATIVE,),
    context=_SCALING_PRIOR,
    param_specs=[
        AgentParam("lr", 1e-4, 1e-1, log_scale=True),
        AgentParam("embedding_dim", 64, 1024, integer=True),
        AgentParam("n_layers", 2, 32, integer=True),
        AgentParam("dropout", 0.0, 0.5),
        AgentParam("n_data", 1e8, 1e10, log_scale=True),
    ],
    objective_names=["logloss"],
    constraint_names=["flops_headroom"],
)
