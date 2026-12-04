# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""ReactionYield (6-D) -- a reaction-tuning family where chemistry context helps.

Continuous-process optimization for a NAMED organic reaction: maximize the
percent yield over six process knobs (temperature, pressure, catalyst loading,
residence time, pH, and water content of the solvent). The same 6-D box is shared
by every reaction in the family; only the *optimal regime* shifts.

The ground truth is a product of phenomenological factor terms, each in (0, 1]:
temperature is an asymmetric bump (Arrhenius-starved when cold, decomposition
when too hot); catalyst has an optimum (too little = incomplete, too much = Pd
black); residence saturates; pressure is near-flat; pH is a basic-window
Gaussian; water has an optimum PLUS a temperature x water interaction so the ideal
water content drifts with temperature. Every factor equals 1 at its regime
optimum, so the global optimum is exactly ``max_yield`` at a single known config.

Why it's a good context test: the plain-language ``context`` names the reaction
and points (via real chemistry) at its favourable regions -- warm+basic+aqueous
for Suzuki, hot+dry for Heck, hot+strong-base+dry for Buchwald-Hartwig, cold+dry
for Grignard. An LLM that knows the chemistry can focus immediately, while a GP
must rediscover each regime from the numbers. Modeled as a BoTorch test function
(maximize), so it flows through the same machinery as every other problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from botorch.test_functions.synthetic import SyntheticTestFunction
from lenz_bench.encoding import Encoding
from lenz_bench.problem import AgentParam, BoTorchProblem
from torch import Tensor

# Real parameter names, in the same column order as _RXN_BOUNDS (used by the
# prior arm so SARA tunes semantic names, not x0..x5).
_RXN_PARAM_NAMES: list[str] = [
    "temperature_C",
    "pressure_bar",
    "catalyst_mol_pct",
    "residence_min",
    "pH",
    "water_frac",
]

# Shared 6-D domain (column order used by the test function's input tensor).
_RXN_BOUNDS: list[tuple[float, float]] = [
    (0.0, 150.0),  # 0 temperature_C
    (1.0, 10.0),  # 1 pressure_bar
    (0.1, 10.0),  # 2 catalyst_mol_pct
    (1.0, 180.0),  # 3 residence_min
    (6.0, 13.0),  # 4 pH
    (0.0, 1.0),  # 5 water_frac
]
_RESIDENCE_MAX: float = 180.0  # upper bound of residence (saturating factor peak)


@dataclass(frozen=True)
class _RxnRegime:
    """Reaction-specific optimum locations and sensitivities for the yield model.

    Each ``(mu, w_lo, w_hi)`` triple is an asymmetric Gaussian (1 at ``mu``, width
    ``w_lo`` below, ``w_hi`` above). Saturating residence uses a ``(t0, tau)`` lag
    and rate. The temperature x water interaction rewards water near
    ``water_mu + water_temp_slope * (T - temp_mu)``, so it coincides with the
    water optimum exactly at the peak.
    """

    max_yield: float
    temp_mu: float
    temp_w_lo: float
    temp_w_hi: float
    cat_mu: float
    cat_w_lo: float
    cat_w_hi: float
    res_t0: float
    res_tau: float
    press_mu: float
    press_w: float
    ph_mu: float
    ph_w: float
    water_mu: float
    water_w: float
    water_temp_slope: float
    inter_w: float


def _asym_gauss(x: Tensor, mu: float, w_lo: float, w_hi: float) -> Tensor:
    """Asymmetric Gaussian: 1 at ``mu``, width ``w_lo`` below, ``w_hi`` above."""
    width = torch.where(x < mu, torch.full_like(x, w_lo), torch.full_like(x, w_hi))
    return torch.exp(-0.5 * ((x - mu) / width) ** 2)


def _saturating(t: Tensor, t0: float, tau: float) -> Tensor:
    """Saturating ramp normalized to 1 at the residence upper bound.

    ``1 - exp(-(t - t0)/tau)`` (clamped at the lag ``t0``) is monotone increasing;
    dividing by its value at ``_RESIDENCE_MAX`` puts the factor in (0, 1] with its
    maximum (= 1) at ``t = _RESIDENCE_MAX``."""
    raw = 1.0 - torch.exp(-(t - t0).clamp(min=0.0) / tau)
    raw_hi = 1.0 - torch.exp(-torch.tensor(max(_RESIDENCE_MAX - t0, 0.0)) / tau)
    return raw / raw_hi


class ReactionYield(SyntheticTestFunction):
    """Percent yield of a named reaction (maximize); a product of factor terms.

    The product reaches ``max_yield`` only when every factor equals 1, i.e. at the
    unique configuration returned by ``reaction_optimum_point``."""

    dim = 6
    continuous_inds = [0, 1, 2, 3, 4, 5]  # noqa: RUF012 -- all knobs are continuous
    _bounds = _RXN_BOUNDS  # noqa: RUF012

    def __init__(
        self,
        reaction: str,
        noise_std: float | None = None,
        negate: bool = False,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.reaction = reaction
        self._regime: _RxnRegime = _reaction_specs()[reaction][0]
        self._optimal_value = self._regime.max_yield
        super().__init__(noise_std=noise_std, negate=negate, dtype=dtype)

    def _evaluate_true(self, X: Tensor) -> Tensor:
        r = self._regime
        temp, press, cat = X[..., 0], X[..., 1], X[..., 2]
        res, ph, water = X[..., 3], X[..., 4], X[..., 5]
        f_temp = _asym_gauss(temp, r.temp_mu, r.temp_w_lo, r.temp_w_hi)
        f_cat = _asym_gauss(cat, r.cat_mu, r.cat_w_lo, r.cat_w_hi)
        f_res = _saturating(res, r.res_t0, r.res_tau)
        f_press = torch.exp(-0.5 * ((press - r.press_mu) / r.press_w) ** 2)
        f_ph = torch.exp(-0.5 * ((ph - r.ph_mu) / r.ph_w) ** 2)
        f_water = torch.exp(-0.5 * ((water - r.water_mu) / r.water_w) ** 2)
        ideal_water = r.water_mu + r.water_temp_slope * (temp - r.temp_mu)
        f_inter = torch.exp(-0.5 * ((water - ideal_water) / r.inter_w) ** 2)
        return r.max_yield * f_temp * f_cat * f_res * f_press * f_ph * f_water * f_inter


def reaction_optimum_point(regime: _RxnRegime) -> list[float]:
    """The unique configuration (in bounds column order) where yield = max_yield:
    residence at its upper bound, every other knob at its regime mean."""
    return [
        regime.temp_mu,
        regime.press_mu,
        regime.cat_mu,
        _RESIDENCE_MAX,
        regime.ph_mu,
        regime.water_mu,
    ]


_PARAM_LEGEND = (
    "Parameters: temperature_C is the reaction temperature in degrees Celsius "
    "(0-150); pressure_bar the pressure in bar (1-10); catalyst_mol_pct the "
    "catalyst loading in mol% (0.1-10); residence_min the reaction time in minutes "
    "(1-180); pH the aqueous-phase pH (6-13); water_frac the volume fraction of "
    "water in the solvent (0-1). The metric is the reaction yield in percent "
    "(higher is better). "
)

_SUZUKI_CONTEXT = (
    "This is a Suzuki-Miyaura cross-coupling (an aryl bromide with an arylboronic "
    "acid, Pd(PPh3)4 catalyst) run in a THF/water mixture with a mild base. "
    + _PARAM_LEGEND
)

_HECK_CONTEXT = (
    "This is a Mizoroki-Heck reaction (an aryl halide with an alkene, Pd(OAc)2 "
    "catalyst) run in an aprotic, largely anhydrous solvent with an amine base. "
    + _PARAM_LEGEND
)

_BUCHWALD_CONTEXT = (
    "This is a Buchwald-Hartwig amination (an aryl halide with an amine, a "
    "Pd/phosphine-ligand catalyst) run under anhydrous conditions with a strong "
    "base such as sodium tert-butoxide. " + _PARAM_LEGEND
)

_GRIGNARD_CONTEXT = (
    "This is the formation/addition of a Grignard reagent (an organomagnesium "
    "halide) in anhydrous ether, initiated with a trace of iodine. " + _PARAM_LEGEND
)


def _reaction_specs() -> dict[str, tuple[_RxnRegime, str]]:
    """Single source of truth: name -> (regime, context) for the whole family.

    A function (not module-scope constants) so the regime dataclasses are only
    constructed on use, per the repo's lazy-import conventions."""
    return {
        "suzuki_yield": (
            _RxnRegime(
                max_yield=95.0,
                temp_mu=70.0,
                temp_w_lo=22.0,
                temp_w_hi=14.0,
                cat_mu=3.5,
                cat_w_lo=1.6,
                cat_w_hi=3.5,
                res_t0=2.0,
                res_tau=20.0,
                press_mu=1.5,
                press_w=9.0,
                ph_mu=9.5,
                ph_w=1.4,
                water_mu=0.45,
                water_w=0.18,
                water_temp_slope=0.0015,
                inter_w=0.25,
            ),
            _SUZUKI_CONTEXT,
        ),
        "heck_yield": (
            _RxnRegime(
                max_yield=88.0,
                temp_mu=120.0,
                temp_w_lo=28.0,
                temp_w_hi=18.0,
                cat_mu=2.0,
                cat_w_lo=1.0,
                cat_w_hi=3.0,
                res_t0=5.0,
                res_tau=35.0,
                press_mu=1.5,
                press_w=9.0,
                ph_mu=9.0,
                ph_w=1.6,
                water_mu=0.1,
                water_w=0.16,
                water_temp_slope=0.001,
                inter_w=0.22,
            ),
            _HECK_CONTEXT,
        ),
        "buchwald_yield": (
            _RxnRegime(
                max_yield=92.0,
                temp_mu=100.0,
                temp_w_lo=24.0,
                temp_w_hi=16.0,
                cat_mu=1.5,
                cat_w_lo=0.8,
                cat_w_hi=2.5,
                res_t0=5.0,
                res_tau=40.0,
                press_mu=1.5,
                press_w=9.0,
                ph_mu=11.5,
                ph_w=1.3,
                water_mu=0.03,
                water_w=0.12,
                water_temp_slope=0.0008,
                inter_w=0.18,
            ),
            _BUCHWALD_CONTEXT,
        ),
        "grignard_yield": (
            _RxnRegime(
                max_yield=80.0,
                temp_mu=5.0,
                temp_w_lo=12.0,
                temp_w_hi=10.0,
                cat_mu=0.5,
                cat_w_lo=0.5,
                cat_w_hi=6.0,
                res_t0=2.0,
                res_tau=15.0,
                press_mu=1.5,
                press_w=9.0,
                ph_mu=8.0,
                ph_w=6.0,
                water_mu=0.0,
                water_w=0.05,
                water_temp_slope=0.0,
                inter_w=0.4,
            ),
            _GRIGNARD_CONTEXT,
        ),
    }


def reaction_problems_old() -> list[BoTorchProblem]:
    """The ORIGINAL (pre-redesign) chemical-reaction-yield family, registered under
    ``<reaction>_yield_old`` keys so it can run alongside the current one.

    Each maximizes yield; the context is the named-reaction chemistry hint (shown
    only to the with-context LLM arm). The key carries the ``_old`` suffix but the
    ``reaction`` kwarg stays the base name, since ``_reaction_specs()`` is keyed on it."""
    param_specs = [
        AgentParam(name, lower, upper)
        for name, (lower, upper) in zip(_RXN_PARAM_NAMES, _RXN_BOUNDS)
    ]
    problems: list[BoTorchProblem] = []
    for name, (_regime, context) in _reaction_specs().items():
        problems.append(
            BoTorchProblem(
                key=f"{name}_old",
                num_trials=40,
                test_problem_class=ReactionYield,
                test_problem_kwargs={"reaction": name},
                lower_is_better=False,  # maximize yield
                baseline_value=0.0,  # a zero-yield baseline (worse than any optimum)
                encodings=(Encoding.NATIVE, Encoding.UNIT),
                context=context,
                param_specs=param_specs,
                objective_names=["yield"],
            )
        )
    return problems
