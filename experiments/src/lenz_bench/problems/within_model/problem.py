# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""WithinModel (GP-sample) objective -- a no-prior single-objective benchmark whose
ground truth is drawn from a GP prior (RBF kernel via random Fourier features), so
it is a smooth-but-multimodal function with steep local optima.

Per seed, a different function is drawn (reproducible: seed -> same function). The
functions are NOT normalized -- the true global minimum is unknown (dim=32, no
tractable dense estimate), so we do not claim an optimum. Scoring uses ``best_value``
(the best objective found), not simple regret. ``_optimal_value`` is set only to a
loose random-sample reference so the Ax machinery is satisfied; it is not the true
optimum and should not be used for regret. Minimize.

The prior arm is given the (true) hint that the function has steep local optima;
the no-prior arm sees only the unit cube. Both arms optimize over ``[0, 1]^dim``
with generic parameter names, so the only prior signal is the hint itself -- which
is exactly what the bounds-usage study needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gpytorch
import torch
from botorch.models import SingleTaskGP
from botorch.sampling.pathwise.prior_samplers import draw_kernel_feature_paths
from botorch.test_functions.base import MultiObjectiveTestProblem
from botorch.test_functions.synthetic import SyntheticTestFunction
from botorch.utils.multi_objective.box_decompositions.dominated import (
    DominatedPartitioning,
)
from gpytorch.kernels import RBFKernel
from gpytorch.likelihoods import GaussianLikelihood
from lenz_bench.encoding import Encoding
from lenz_bench.problem import AgentSpec, BoTorchProblem, Problem, ProblemMeta
from torch import Tensor

_NUM_RFF = 1024  # random Fourier features for the path sample
# The min estimate is only a loose, UNUSED reference optimum (we score best_value),
# and it is recomputed on every oracle `./evaluate` subprocess -- keep it cheap.
_OPT_SAMPLES = 2048

_WM_CONTEXT = (
    "The black-box objective is a smooth function known to have steep local optima "
    "-- many narrow, high-curvature basins -- so good regions are small and easy to "
    "step over. The metric (lower is better) is minimized over the given box."
)


class GPSampleObjective(SyntheticTestFunction):
    """A single draw from a GP prior (RBF/RFF); the raw sample (no normalization).

    ``seed`` selects the draw; ``lengthscale`` sets the wiggliness (smaller = steeper,
    more local optima). Minimized. ``_optimal_value`` is a loose random-sample
    reference (not the true optimum); score with ``best_value``."""

    def __init__(
        self,
        dim: int = 1,
        seed: int = 30,
        lengthscale: float = 0.1,
        noise_std: float | None = None,  # Ax sets noise on the runner, not the fn
        negate: bool = False,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.dim = dim
        self.continuous_inds: list[int] = list(range(dim))
        bounds = [(0.0, 1.0) for _ in range(dim)]
        super().__init__(noise_std=noise_std, negate=negate, bounds=bounds, dtype=dtype)
        self.seed = seed
        self.lengthscale = lengthscale
        self._sample = self._draw_sample(seed, lengthscale, dim)
        # Loose reference only (true min unknown in high dim); not used for scoring.
        self._optimal_value = self._estimate_min()

    def _draw_sample(self, seed: int, lengthscale: float, dim: int) -> Any:
        kernel = RBFKernel()
        likelihood = GaussianLikelihood()
        model = SingleTaskGP(
            train_X=torch.empty((0, dim), dtype=torch.double),
            train_Y=torch.empty((0, 1), dtype=torch.double),
            covar_module=kernel,
            likelihood=likelihood,
            outcome_transform=None,
        )
        kernel.lengthscale = lengthscale
        with gpytorch.settings.prior_mode(True):
            torch.manual_seed(seed)
            return draw_kernel_feature_paths(
                model, sample_shape=torch.Size([1]), num_features=_NUM_RFF
            )

    def _raw(self, X: Tensor) -> Tensor:
        """Path values for X of shape (..., dim) -> (...,)."""
        batch = X.shape[:-1]
        flat = X.reshape(-1, self.dim)
        out = self._sample(flat).reshape(-1)  # (n,)
        return out.reshape(batch)

    def _estimate_min(self) -> float:
        with torch.no_grad():
            if self.dim == 1:
                grid = torch.linspace(0.0, 1.0, _OPT_SAMPLES, dtype=torch.double)
                x = grid.unsqueeze(-1)
            else:
                gen = torch.Generator().manual_seed(self.seed + 987654321)
                x = torch.rand(
                    _OPT_SAMPLES, self.dim, generator=gen, dtype=torch.double
                )
            return float(self._raw(x).min())

    def _evaluate_true(self, X: Tensor) -> Tensor:
        with torch.no_grad():
            return self._raw(X)  # raw sample; no normalization


class WithinModelProblem(Problem):
    """A GP-sample objective with a different function per seed (reproducible).

    Mirrors the shifted-synthetic wiring: the same seed drives both the baselines'
    ``ax_problem`` and SARA's ``evaluate`` oracle, so both arms see the identical
    drawn function. The optimum is 0 for every seed, so ``meta`` is seed-invariant."""

    def __init__(
        self,
        key: str,
        dim: int,
        lengthscale: float,
        num_trials: int,
        context: str | None,
    ) -> None:
        self.key = key
        self.num_trials = num_trials
        self._dim = dim
        self._lengthscale = lengthscale
        self._context = context
        self.encodings: tuple[Encoding, ...] = (Encoding.NATIVE, Encoding.UNIT)

    def _instance(self, seed: int | None) -> BoTorchProblem:
        return BoTorchProblem(
            key=self.key,
            num_trials=self.num_trials,
            test_problem_class=GPSampleObjective,
            test_problem_kwargs={
                "dim": self._dim,
                "lengthscale": self._lengthscale,
                "seed": 30 + (0 if seed is None else int(seed)),
            },
            lower_is_better=True,
            baseline_value=0.0,
            encodings=self.encodings,
            context=self._context,
        )

    def ax_problem(
        self, encoding: Encoding = Encoding.NATIVE, seed: int | None = None
    ) -> Any:
        return self._instance(seed).ax_problem(encoding)

    def evaluate(
        self,
        config: Mapping[str, float],
        encoding: Encoding,
        seed: int | None = None,
        noise_fraction: float = 0.0,
    ) -> dict[str, float]:
        return self._instance(seed).evaluate(
            config, encoding, seed=seed, noise_fraction=noise_fraction
        )

    def meta(self, encoding: Encoding = Encoding.NATIVE) -> ProblemMeta:
        return self._instance(0).meta(encoding)

    def agent_spec(self, encoding: Encoding) -> AgentSpec:
        return self._instance(0).agent_spec(encoding)


# dim=32, lengthscale=0.1, horizon=200: a high-dim steep-local-optima study. The
# bounds-usage analysis becomes per-coordinate (how many of the 32 dims she pushes
# to an edge over time). Scored by best_value (no known optimum in 32-D).
WITHIN_MODEL: WithinModelProblem = WithinModelProblem(
    key="within_model",
    dim=32,
    lengthscale=0.1,
    num_trials=200,
    context=_WM_CONTEXT,
)


def gp_sample_problems() -> list[WithinModelProblem]:
    """GP prior sample-path objectives over ``[0, 1]^d`` (RBF, lengthscale 0.2) at
    4/8/12/16-D with horizons 50/100/150/200 — unrecognizable black-box synthetics
    (a random draw has no textbook optimum to memorize) sweeping dimension at a
    fixed correlation length. No prior context (blind both arms); scored by
    best_value (no known optimum), and the RunLog stores every trial for plots."""
    return [
        WithinModelProblem(
            key="gp_sample_4d", dim=4, lengthscale=0.2, num_trials=50, context=None
        ),
        WithinModelProblem(
            key="gp_sample_8d", dim=8, lengthscale=0.2, num_trials=100, context=None
        ),
        WithinModelProblem(
            key="gp_sample_12d", dim=12, lengthscale=0.2, num_trials=150, context=None
        ),
        WithinModelProblem(
            key="gp_sample_16d", dim=16, lengthscale=0.2, num_trials=200, context=None
        ),
        WithinModelProblem(
            key="gp_sample_32d", dim=32, lengthscale=0.2, num_trials=150, context=None
        ),
        WithinModelProblem(
            key="gp_sample_50d", dim=50, lengthscale=0.2, num_trials=150, context=None
        ),
    ]


def _draw_gp_path(seed: int, lengthscale: float, dim: int) -> Any:
    """One GP prior sample path (RBF/RFF) over ``[0, 1]^dim`` -- same recipe as the
    single-objective ``GPSampleObjective._draw_sample``, factored out for the MOO."""
    kernel = RBFKernel()
    model = SingleTaskGP(
        train_X=torch.empty((0, dim), dtype=torch.double),
        train_Y=torch.empty((0, 1), dtype=torch.double),
        covar_module=kernel,
        likelihood=GaussianLikelihood(),
        outcome_transform=None,
    )
    kernel.lengthscale = lengthscale
    with gpytorch.settings.prior_mode(True):
        torch.manual_seed(seed)
        return draw_kernel_feature_paths(
            model, sample_shape=torch.Size([1]), num_features=_NUM_RFF
        )


def _path_values(sample: Any, X: Tensor, dim: int) -> Tensor:
    """Path values for X of shape (..., dim) -> (...,)."""
    batch = X.shape[:-1]
    out = sample(X.reshape(-1, dim)).reshape(-1)
    return out.reshape(batch)


class GPSampleMOOObjective(MultiObjectiveTestProblem):
    """A multi-objective black box whose objectives are ``m`` *independent* GP prior
    sample paths (RBF/RFF) over ``[0, 1]^dim``, all minimized. A random draw has no
    textbook Pareto front (unlike DTLZ2), so the agent can't solve it by recognition.
    Objectives are marginally ~N(0, 1); the reference point is the origin (0 = an
    "OK/average" solution -- we score the front that dominates it). Different draw per
    ``seed`` (reproducible)."""

    def __init__(
        self,
        dim: int = 6,
        num_objectives: int = 2,
        seed: int = 30,
        lengthscale: float = 0.2,
        noise_std: float | None = None,
        negate: bool = False,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.num_objectives = num_objectives
        self.dim = dim
        self.continuous_inds: list[int] = list(range(dim))
        self._bounds = [(0.0, 1.0) for _ in range(dim)]
        # Reference point in OBJECTIVE space = the origin (objectives are ~N(0,1), so
        # 0 is the mean). HV counts only the front that beats 0 in every objective;
        # the same ref goes to baselines and SARA -> a fair MOO comparison.
        self._ref_point = [0.0 for _ in range(num_objectives)]
        self.seed = seed
        self.lengthscale = lengthscale
        self._samples: list[Any] = [
            _draw_gp_path(seed + i, lengthscale, dim) for i in range(num_objectives)
        ]
        super().__init__(noise_std=noise_std, negate=negate, dtype=dtype)
        # Loose reference max-HV (dense random sample vs the origin): a stored anchor
        # only -- scoring uses the achieved HV, not regret to this. Not the true max.
        self._max_hv = self._estimate_max_hv()

    def _raw_all(self, X: Tensor) -> Tensor:
        cols = [_path_values(s, X, self.dim) for s in self._samples]
        return torch.stack(cols, dim=-1)  # (..., num_objectives)

    def _estimate_max_hv(self) -> float:
        with torch.no_grad():
            gen = torch.Generator().manual_seed(self.seed + 987654321)
            x = torch.rand(_OPT_SAMPLES, self.dim, generator=gen, dtype=torch.double)
            y = self._raw_all(x)  # (N, m), minimized
            # maximization frame: maximize -y vs ref = -ref_point (the origin).
            ref = -torch.tensor(self._ref_point, dtype=torch.double)
            part = DominatedPartitioning(ref_point=ref, Y=-y)
            return float(part.compute_hypervolume())

    def _evaluate_true(self, X: Tensor) -> Tensor:
        with torch.no_grad():
            return self._raw_all(X)


class GPSampleMOOProblem(Problem):
    """A GP-sample multi-objective problem, a different draw per seed (reproducible).
    No-prior only (UNIT); scored by hypervolume vs the origin. Mirrors
    ``WithinModelProblem`` so baselines and SARA see the same drawn front."""

    def __init__(
        self,
        key: str,
        dim: int,
        lengthscale: float,
        num_objectives: int,
        num_trials: int,
        fixed_seed: int | None = None,
    ) -> None:
        self.key = key
        self.num_trials = num_trials
        self._dim = dim
        self._lengthscale = lengthscale
        self._num_objectives = num_objectives
        # When set, the GP draw is pinned to this logical seed regardless of the
        # replication seed -- so the replication seed perturbs only the optimizer
        # (baselines' benchmark_replication, SARA's LENZ_SEED), giving a
        # fixed-function-with-N-replications study instead of one-function-per-seed.
        self._fixed_seed = fixed_seed
        self.encodings: tuple[Encoding, ...] = (Encoding.NATIVE, Encoding.UNIT)

    def _instance(self, seed: int | None) -> BoTorchProblem:
        logical = (
            self._fixed_seed
            if self._fixed_seed is not None
            else (0 if seed is None else int(seed))
        )
        return BoTorchProblem(
            key=self.key,
            num_trials=self.num_trials,
            test_problem_class=GPSampleMOOObjective,
            test_problem_kwargs={
                "dim": self._dim,
                "lengthscale": self._lengthscale,
                "num_objectives": self._num_objectives,
                "seed": 30 + logical,
            },
            lower_is_better=True,
            baseline_value=0.0,
            encodings=self.encodings,
            context=None,
        )

    def ax_problem(
        self, encoding: Encoding = Encoding.NATIVE, seed: int | None = None
    ) -> Any:
        return self._instance(seed).ax_problem(encoding)

    def evaluate(
        self,
        config: Mapping[str, float],
        encoding: Encoding,
        seed: int | None = None,
        noise_fraction: float = 0.0,
    ) -> dict[str, float]:
        return self._instance(seed).evaluate(
            config, encoding, seed=seed, noise_fraction=noise_fraction
        )

    def meta(self, encoding: Encoding = Encoding.NATIVE) -> ProblemMeta:
        return self._instance(0).meta(encoding)

    def agent_spec(self, encoding: Encoding) -> AgentSpec:
        return self._instance(0).agent_spec(encoding)


# 6-D, 2-objective GP-sample MOO (ls=0.2, T=60): an unrecognizable stand-in for
# DTLZ2 -- no textbook front to memorize; hypervolume scored vs the origin.
GP_SAMPLE_MOO_2D: GPSampleMOOProblem = GPSampleMOOProblem(
    key="gp_sample_moo_2d",
    dim=6,
    lengthscale=0.2,
    num_objectives=2,
    num_trials=60,
)

# The GP-sample MOO grid: input dim x budget, always 2 objectives. The draw depends
# only on (dim, seed), so for a fixed dim the budgets share the same function -- T is
# a pure budget ablation. Keys: gp_sample_moo_d{dim}_t{budget}.
_GP_MOO_DIMS: tuple[int, ...] = (2, 4, 6, 8)
_GP_MOO_BUDGETS: tuple[int, ...] = (40, 60, 80, 120)


def gp_sample_moo_problems() -> list[GPSampleMOOProblem]:
    """The dim x budget grid of GP-sample MOO problems (2 objectives each)."""
    return [
        GPSampleMOOProblem(
            key=f"gp_sample_moo_d{d}_t{t}",
            dim=d,
            lengthscale=0.2,
            num_objectives=2,
            num_trials=t,
        )
        for d in _GP_MOO_DIMS
        for t in _GP_MOO_BUDGETS
    ]


# The paired dim/budget ladder with the GP draw PINNED to one logical seed, so a
# sweep over replication seeds is N repetitions on ONE function per cell (isolates
# optimizer variance). Keys: gp_sample_moo_d{dim}_fix{seed}_t{budget}.
_GP_MOO_LADDER: tuple[tuple[int, int], ...] = ((2, 40), (4, 60), (6, 80), (8, 120))


def gp_sample_moo_fixed_problems(fixed_seed: int = 42) -> list[GPSampleMOOProblem]:
    """The paired ladder with the function pinned to ``fixed_seed`` (per dim)."""
    return [
        GPSampleMOOProblem(
            key=f"gp_sample_moo_d{d}_fix{fixed_seed}_t{t}",
            dim=d,
            lengthscale=0.2,
            num_objectives=2,
            num_trials=t,
            fixed_seed=fixed_seed,
        )
        for d, t in _GP_MOO_LADDER
    ]
