# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""ReactionYield (6-D) -- a reaction-tuning family where chemistry knowledge helps.

Continuous-process optimization for a NAMED organic reaction: maximize the percent
yield over six shared process knobs (temperature, pressure, catalyst loading,
residence time, base strength, and water content). The same 6-D box is shared by
every reaction in the family; only the *optimal regime* shifts.

The ground truth is a product of phenomenological factor terms, each in [0, 1]:
temperature is an asymmetric bump (Arrhenius-starved when cold, decomposition when
too hot); catalyst has an optimum (too little = incomplete, too much = catalyst
death); residence has an asymmetric optimum (incomplete when short, degradation
when prolonged); base strength is a per-reaction window; water has an optimum PLUS
a temperature x water interaction so the ideal water content drifts with
temperature. Every factor equals 1 at its regime optimum, so the global optimum is
exactly ``max_yield``.

Two dimensions are INTENTIONALLY inactive -- designed nuisance knobs (a synthetic
benchmark wants some irrelevant dimensions to see whether the optimizer identifies
and ignores them): ``pressure_bar`` is flat for ALL reactions (``f_press == 1``),
and ``base_strength`` is flat for the Cu-catalyzed Grignard addition (there is no
added base to tune). Documented here so the flatness reads as design, not a bug.

``base_strength`` is a DIMENSIONLESS 0-1 knob, NOT pH: a universal pH/pKa scale is
not physically valid across these solvents (aqueous-tolerant Suzuki, anhydrous
Buchwald, ethereal Grignard), so we abstract "how strong a base" to [0, 1]
(0 = weak/no base, 1 = very strong base).

Why it's a good knowledge test: the plain-language ``context`` names ONLY the
reaction and the shared search space -- it does NOT reveal the favourable regions.
An LLM that knows the chemistry (Suzuki: moderate base + some water tolerated;
Heck/Buchwald: hotter and dry, Buchwald wants a strong base; Cu-Grignard: cold and
strictly anhydrous) can focus immediately, while a GP must rediscover each regime
from the numbers. Modeled as a BoTorch test function (maximize).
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
    "base_strength",
    "water_frac",
]

# Shared 6-D domain (column order used by the test function's input tensor).
_RXN_BOUNDS: list[tuple[float, float]] = [
    (0.0, 150.0),  # 0 temperature_C
    (1.0, 10.0),  # 1 pressure_bar (inactive nuisance)
    (0.1, 10.0),  # 2 catalyst_mol_pct
    (1.0, 180.0),  # 3 residence_min
    (0.0, 1.0),  # 4 base_strength (dimensionless; inactive for Grignard)
    (0.0, 1.0),  # 5 water_frac
]
_PRESSURE_NOMINAL: float = 5.5  # pressure is flat; reported optimum uses the midpoint


@dataclass(frozen=True)
class _RxnRegime:
    """Reaction-specific optimum locations and sensitivities for the yield model.

    Each ``(mu, w_lo, w_hi)`` triple is an asymmetric Gaussian (1 at ``mu``, width
    ``w_lo`` below, ``w_hi`` above). ``base_mu`` is the base-strength optimum; set
    it to ``None`` to make base strength inactive -- flat -- for that reaction. The
    temperature x water interaction rewards water near
    ``water_mu + water_temp_slope * (T - temp_mu)``. Pressure is flat for all
    reactions, so it has no regime parameters.
    """

    max_yield: float
    temp_mu: float
    temp_w_lo: float
    temp_w_hi: float
    cat_mu: float
    cat_w_lo: float
    cat_w_hi: float
    res_mu: float
    res_w_lo: float
    res_w_hi: float
    base_mu: float | None  # None -> base strength inactive (flat) for this reaction
    base_w: float
    water_mu: float
    water_w: float
    water_temp_slope: float
    inter_w: float


def _asym_gauss(x: Tensor, mu: float, w_lo: float, w_hi: float) -> Tensor:
    """Asymmetric Gaussian: 1 at ``mu``, width ``w_lo`` below, ``w_hi`` above."""
    width = torch.where(x < mu, torch.full_like(x, w_lo), torch.full_like(x, w_hi))
    return torch.exp(-0.5 * ((x - mu) / width) ** 2)


class ReactionYield(SyntheticTestFunction):
    """Percent yield of a named reaction (maximize); a product of factor terms.

    The product reaches ``max_yield`` when every active factor equals 1.
    ``reaction_optimum_point`` returns one such configuration; the inactive knobs
    (pressure always, base strength for Grignard) contribute a constant factor of 1
    regardless of their value."""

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
        res, base, water = X[..., 3], X[..., 4], X[..., 5]
        f_temp = _asym_gauss(temp, r.temp_mu, r.temp_w_lo, r.temp_w_hi)
        f_cat = _asym_gauss(cat, r.cat_mu, r.cat_w_lo, r.cat_w_hi)
        f_res = _asym_gauss(res, r.res_mu, r.res_w_lo, r.res_w_hi)
        f_press = torch.ones_like(press)  # pressure is an intentional flat nuisance
        if r.base_mu is None:
            f_base = torch.ones_like(base)  # base strength inactive (Grignard)
        else:
            f_base = torch.exp(-0.5 * ((base - r.base_mu) / r.base_w) ** 2)
        f_water = torch.exp(-0.5 * ((water - r.water_mu) / r.water_w) ** 2)
        ideal_water = r.water_mu + r.water_temp_slope * (temp - r.temp_mu)
        f_inter = torch.exp(-0.5 * ((water - ideal_water) / r.inter_w) ** 2)
        return (
            r.max_yield * f_temp * f_cat * f_res * f_press * f_base * f_water * f_inter
        )


def reaction_optimum_point(regime: _RxnRegime) -> list[float]:
    """One configuration (in bounds column order) where yield = max_yield.

    Every active knob is at its regime mean; inactive knobs (pressure always, base
    strength for Grignard) are at a nominal in-box value.
    """
    return [
        regime.temp_mu,
        _PRESSURE_NOMINAL,
        regime.cat_mu,
        regime.res_mu,
        regime.base_mu if regime.base_mu is not None else 0.5,
        regime.water_mu,
    ]


# The context shows ONLY the reaction identity and the shared search space -- never
# the favourable regions (that is the knowledge the LLM arm must supply itself).
_SHARED_SPACE: str = """### Shared search space

| Parameter        | Range  | Meaning                                                |
|------------------|--------|--------------------------------------------------------|
| temperature_C    | 0-150  | Reaction temperature                                   |
| pressure_bar     | 1-10   | Reaction pressure                                      |
| catalyst_mol_pct | 0.1-10 | Catalyst loading (mol %)                               |
| residence_min    | 1-180  | Residence time                                         |
| base_strength    | 0-1    | Dimensionless: 0 = weak/no base; 1 = very strong base  |
| water_frac       | 0-1    | Volume fraction of water                               |

The metric is the reaction yield in percent (higher is better)."""


def _context(reaction_line: str) -> str:
    return f"{reaction_line}\n\n{_SHARED_SPACE}"


def _reaction_specs() -> dict[str, tuple[_RxnRegime, str]]:
    """Single source of truth: name -> (regime, context) for the whole family.

    A function (not module-scope constants) so the regime dataclasses are only
    constructed on use, per the repo's lazy-import conventions. Regimes encode the
    favourable regions; the context does NOT reveal them."""
    return {
        "suzuki_yield": (
            _RxnRegime(
                max_yield=95.0,
                temp_mu=62.0,  # broadly favourable 50-90 C
                temp_w_lo=22.0,
                temp_w_hi=24.0,
                cat_mu=2.4,  # broadly favourable 1-5 mol%
                cat_w_lo=1.6,
                cat_w_hi=3.5,
                res_mu=74.0,  # broadly favourable 30-120 min
                res_w_lo=28.0,
                res_w_hi=65.0,
                base_mu=0.47,  # broadly favourable 0.4-0.7 (moderate base)
                base_w=0.25,
                water_mu=0.32,  # broadly favourable 0.2-0.6 (aqueous-tolerant)
                water_w=0.16,
                water_temp_slope=0.002,
                inter_w=0.25,
            ),
            _context("This is a Suzuki-Miyaura cross-coupling."),
        ),
        "heck_yield": (
            _RxnRegime(
                max_yield=88.0,
                temp_mu=132.0,  # broadly favourable 90-140 C
                temp_w_lo=26.0,
                temp_w_hi=16.0,
                cat_mu=1.1,  # broadly favourable 0.5-3 mol%
                cat_w_lo=0.9,
                cat_w_hi=4.5,
                res_mu=138.0,  # broadly favourable 30-180 min
                res_w_lo=70.0,
                res_w_hi=45.0,
                base_mu=0.71,  # broadly favourable 0.5-0.75
                base_w=0.12,
                water_mu=0.06,  # water-tolerant instance; dry conditions remain viable
                water_w=0.18,
                water_temp_slope=-0.001,
                inter_w=0.22,
            ),
            _context("This is a Mizoroki-Heck reaction."),
        ),
        "buchwald_yield": (
            _RxnRegime(
                max_yield=92.0,
                temp_mu=86.0,  # broadly favourable 70-120 C
                temp_w_lo=24.0,
                temp_w_hi=22.0,
                cat_mu=2.7,  # broadly favourable 0.5-3 mol%
                cat_w_lo=1.4,
                cat_w_hi=3.5,
                res_mu=102.0,  # broadly favourable 30-180 min
                res_w_lo=35.0,
                res_w_hi=55.0,
                base_mu=0.9,  # broadly favourable 0.8-1.0 (strong base)
                base_w=0.18,
                water_mu=0.007,  # trace-water-tolerant but still dry
                water_w=0.04,
                water_temp_slope=0.0005,
                inter_w=0.08,
            ),
            _context("This is a Buchwald-Hartwig amination."),
        ),
        "grignard_yield": (
            _RxnRegime(
                max_yield=80.0,
                temp_mu=7.0,  # broadly favourable 0-25 C (cold)
                temp_w_lo=12.0,
                temp_w_hi=10.0,
                cat_mu=4.2,  # Cu loading, broadly favourable 1-5 mol%
                cat_w_lo=1.5,
                cat_w_hi=4.0,
                res_mu=42.0,  # broadly favourable 10-90 min
                res_w_lo=18.0,
                res_w_hi=65.0,
                base_mu=None,  # base strength inactive (no added base to tune)
                base_w=0.2,
                water_mu=0.0,  # strictly anhydrous
                water_w=0.008,
                water_temp_slope=0.0,
                inter_w=0.4,
            ),
            _context("Cu-catalyzed conjugate addition of a Grignard reagent."),
        ),
    }


def reaction_problems() -> list[BoTorchProblem]:
    """The chemical-reaction-yield tuning family (shared 6-D box, shifting optima).

    Each maximizes yield; the context names the reaction + the shared search space
    (shown only to the with-context LLM arm), never the favourable regions."""
    param_specs = [
        AgentParam(name, lower, upper)
        for name, (lower, upper) in zip(_RXN_PARAM_NAMES, _RXN_BOUNDS)
    ]
    problems: list[BoTorchProblem] = []
    for name, (_regime, context) in _reaction_specs().items():
        problems.append(
            BoTorchProblem(
                key=name,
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
