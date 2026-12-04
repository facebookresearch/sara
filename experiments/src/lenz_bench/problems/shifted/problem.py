# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Per-seed shifted synthetics -- an *additional* family that relocates each
problem's optimum to a random, reproducible interior point.

The plain synthetics have their optima at memorizable / exploitable locations
(Ackley at the box center = unit-cube center; the standard bounds fingerprint the
function). Even under the hidden unit-cube arm, an agent can hit Ackley's optimum
by evaluating the cube center. Shifting the input by a per-seed offset moves the
optimum off those spots, so genuine optimization is required -- while staying
reproducible (seed -> same shift) and directly comparable to the unshifted twin
(the objective values, reference point, and worst-feasible value are unchanged by
an input translation).

One shifted variant per synthetic, keyed ``<base>_shifted``. The offset is baked
into a dynamically-created subclass of the base BoTorch problem (so MOO /
constrained ``isinstance`` and all scoring anchors are inherited), and the same
seed is used by both the baselines (``ax_problem``) and the SARA oracle
(``evaluate``), so both arms see the identical shifted function.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from botorch.test_functions.base import BaseTestProblem
from lenz_bench.encoding import Encoding
from lenz_bench.problem import AgentSpec, BoTorchProblem, Problem, ProblemMeta
from torch import Tensor

# Offset magnitude as a fraction of each dimension's range (drawn in +-this).
_SHIFT_FRAC = 0.25

_SHIFTED_CLASSES: dict[type[BaseTestProblem], type[BaseTestProblem]] = {}


def _resolve(cls: type[BaseTestProblem] | str) -> type[BaseTestProblem]:
    if isinstance(cls, str):
        from botorch.test_functions import synthetic

        return getattr(synthetic, cls)
    return cls


def _shifted_class(base_cls: type[BaseTestProblem]) -> type[BaseTestProblem]:
    """A subclass of ``base_cls`` that evaluates the base at ``X - shift``.

    Subclassing preserves the base's type (MOO/constrained) and every scoring
    anchor (optimal_value, max_hv, ref_point, worst_feasible), which an input
    translation leaves unchanged."""
    if base_cls not in _SHIFTED_CLASSES:

        class _Shifted(base_cls):  # pyre-ignore[case-insensitive-base]
            def __init__(self, shift: list[float], **kwargs: Any) -> None:
                super().__init__(**kwargs)
                self._shift: Tensor = torch.tensor(shift, dtype=torch.double)

            def _shifted_input(self, X: Tensor) -> Tensor:
                # Clamp back into the box: some base problems re-validate their
                # input internally (e.g. BraninCurrin calls the public Branin),
                # and X - shift can leave the box near the edges. The relocated
                # optimum is interior, so it is never clamped; only far edges
                # flatten.
                shifted = X - self._shift.to(X)
                return torch.clamp(shifted, self.bounds[0], self.bounds[1])

            def _evaluate_true(self, X: Tensor) -> Tensor:
                return super()._evaluate_true(self._shifted_input(X))

            def _evaluate_slack_true(self, X: Tensor) -> Tensor:
                return super()._evaluate_slack_true(self._shifted_input(X))

        _Shifted.__name__ = f"Shifted{base_cls.__name__}"
        _SHIFTED_CLASSES[base_cls] = _Shifted
    return _SHIFTED_CLASSES[base_cls]


def _shift_for(seed: int, fn: BaseTestProblem) -> list[float]:
    """A reproducible per-seed input offset in +-``_SHIFT_FRAC`` of each range."""
    lower, upper = fn.bounds[0].tolist(), fn.bounds[1].tolist()
    generator = torch.Generator().manual_seed(int(seed))
    unit = torch.rand(fn.dim, generator=generator)  # in [0, 1)
    return [
        float((2.0 * unit[i] - 1.0) * _SHIFT_FRAC * (upper[i] - lower[i]))
        for i in range(fn.dim)
    ]


class ShiftedProblem(Problem):
    """A synthetic whose optimum is randomly relocated per seed (reproducible)."""

    def __init__(self, base: BoTorchProblem) -> None:
        self._base = base
        self.key = f"{base.key}_shifted"
        self.num_trials = base.num_trials
        self.encodings: tuple[Encoding, ...] = (Encoding.NATIVE, Encoding.UNIT)

    def _instance(self, seed: int | None) -> BoTorchProblem:
        base = self._base
        shifted_cls = _shifted_class(_resolve(base.test_problem_class))
        shift = _shift_for(0 if seed is None else seed, base._botorch)
        # The shifted subclass name isn't in Ax's baseline table, so a base that
        # relied on the table (baseline_value=None) needs an explicit fallback (it
        # only feeds Ax's own score, which we ignore -- must beat the optimum).
        baseline_value = 0.0 if base.baseline_value is None else base.baseline_value
        return BoTorchProblem(
            key=self.key,
            num_trials=self.num_trials,
            test_problem_class=shifted_cls,
            test_problem_kwargs={**base.test_problem_kwargs, "shift": shift},
            lower_is_better=base.lower_is_better,
            baseline_value=baseline_value,
            encodings=self.encodings,
        )

    def ax_problem(self, encoding: Encoding = Encoding.NATIVE, seed: int | None = None):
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


class _OptHintShiftedProblem(ShiftedProblem):
    """A shifted synthetic that additionally hands SARA a value hint via the prior
    arm's context (e.g. an approximate optimal objective value). The no-prior (UNIT)
    arm still sees nothing; only ``sara_prior`` receives the hint."""

    def __init__(self, base: BoTorchProblem, context: str) -> None:
        super().__init__(base)
        self.key = f"{base.key}_shifted_opthint"
        self._context = context

    def _instance(self, seed: int | None) -> BoTorchProblem:
        inst = super()._instance(seed)
        inst.context = self._context  # -> agent_spec(NATIVE).prior = the hint
        return inst


def ackley20_opthint_problem() -> ShiftedProblem:
    """Shifted Ackley-20 whose prior arm is told the (true) optimal value is ~0."""
    from lenz_bench.problems.ackley20.problem import ACKLEY20

    return _OptHintShiftedProblem(
        ACKLEY20, "I believe the optimal value of this is approximately 0."
    )


def shifted_problems() -> list[ShiftedProblem]:
    """One shifted variant per synthetic (imported lazily to avoid cycles)."""
    from lenz_bench.problems.ackley10.problem import ACKLEY10
    from lenz_bench.problems.ackley20.problem import ACKLEY20
    from lenz_bench.problems.ackley31.problem import ACKLEY31
    from lenz_bench.problems.branin.problem import BRANIN
    from lenz_bench.problems.constrained_hartmann6.problem import CONSTRAINED_HARTMANN6
    from lenz_bench.problems.griewank10.problem import GRIEWANK10
    from lenz_bench.problems.hartmann6.problem import HARTMANN6
    from lenz_bench.problems.michalewicz5.problem import MICHALEWICZ5
    from lenz_bench.problems.rastrigin10.problem import RASTRIGIN10
    from lenz_bench.problems.rosenbrock10.problem import ROSENBROCK10
    from lenz_bench.problems.shekel.problem import SHEKEL
    from lenz_bench.problems.styblinski10.problem import STYBLINSKI10

    # No MOO here: branin_currin has boundary-touching Pareto inputs, so the
    # shift-with-clamp clips the reachable front (HV collapses per seed) -- and a
    # multi-objective problem has no memorizable center-exploit for shifting to
    # defend against anyway. SOO/constrained optima are interior, so clamp is safe.
    bases = [
        BRANIN,
        HARTMANN6,
        ACKLEY10,
        ACKLEY20,
        ACKLEY31,
        CONSTRAINED_HARTMANN6,
        # surrogate-hard synthetics (see analysis): deceptive valleys, lattices,
        # non-separable ripples, needle ridges, foxholes; + a separable control.
        ROSENBROCK10,
        RASTRIGIN10,
        GRIEWANK10,
        MICHALEWICZ5,
        SHEKEL,
        STYBLINSKI10,
    ]
    return [ShiftedProblem(base) for base in bases]
