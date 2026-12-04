# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Penicillin (7-D, 3 objectives) -- a fed-batch fermentation MOO where bioprocess
context helps.

BoTorch's ``Penicillin`` simulator (Liang 2021): a *Penicillium chrysogenum*
fed-batch fermentation integrated as a 2500-step ODE. Three objectives, all
defined for MINIMIZATION:

- column 0: the NEGATIVE penicillin yield (minimizing it maximizes production);
- column 1: CO2 byproduct concentration;
- column 2: fermentation time.

Seven process knobs (botorch column order): culture volume, biomass, temperature,
glucose, substrate feed rate, substrate feed concentration, and pH. The wrapper
auto-classifies this as ``moo`` from ``num_objectives``/``_ref_point``/``max_hv``.
The reference point is BoTorch's heuristic (``infer_reference_point`` on an NSGA-II
front), so ``max_hv`` is measured against exactly that point.

Why it's a good context test: the with-prior arm gets real bioprocess names and a
minimal ``context`` that only *identifies* the process (fed-batch penicillin
fermentation), explains the objective encoding (that the yield objective is
negated), and lists the parameters -- it does NOT hand over favourable regions. An
LLM that knows fermentation should infer the regime itself (cool, mildly acidic,
low free glucose, controlled feed), just as a chemist infers a reaction's window
from its name; a GP must rediscover it from the numbers. Note input 6 is the
actual pH: the simulator derives [H+] = 10**(-pH).
"""

from __future__ import annotations

from botorch.test_functions.multi_objective import Penicillin
from lenz_bench.encoding import Encoding
from lenz_bench.problem import AgentParam, BoTorchProblem

# Real names in the botorch input-column order (see Penicillin._bounds).
_PARAM_NAMES: list[str] = [
    "culture_volume_L",  # 0 V
    "biomass_conc",  # 1 X
    "temperature_K",  # 2 T
    "glucose_conc",  # 3 S
    "substrate_feed_rate",  # 4 F
    "substrate_feed_conc",  # 5 s_f
    "pH",  # 6 H_ (input is pH; the simulator uses [H+] = 10**(-pH))
]
_BOUNDS: list[tuple[float, float]] = [
    (60.0, 120.0),
    (0.05, 18.0),
    (293.0, 303.0),
    (0.05, 18.0),
    (0.01, 0.5),
    (500.0, 700.0),
    (5.0, 6.5),
]

_PENICILLIN_CONTEXT = (
    "This is a fed-batch penicillin fermentation with Penicillium chrysogenum (the "
    "Liang 2021 simulator). It is multi-objective and all three objectives are "
    "minimized: `neg_penicillin_yield` is the negative of the penicillin "
    "concentration (so minimizing it maximizes production), `co2` is the CO2 "
    "byproduct concentration, and `ferment_time` is the time to finish. Map the "
    "trade-off; do not chase a single objective. "
    "Parameters: culture_volume_L is the medium volume in litres (60-120); "
    "biomass_conc the initial biomass concentration (0.05-18); temperature_K the "
    "temperature in Kelvin (293-303); glucose_conc the initial glucose "
    "concentration (0.05-18); substrate_feed_rate the feed flow rate (0.01-0.5); "
    "substrate_feed_conc the substrate concentration in the feed (500-700); pH the "
    "culture pH (5.0-6.5)."
)


def penicillin_problem() -> BoTorchProblem:
    """The fed-batch penicillin fermentation (3-objective MOO). The bioprocess
    context is shown only to the with-prior LLM arm."""
    param_specs = [
        AgentParam(name, lower, upper)
        for name, (lower, upper) in zip(_PARAM_NAMES, _BOUNDS)
    ]
    return BoTorchProblem(
        key="penicillin",
        num_trials=60,  # matches the branin_currin MOO budget
        test_problem_class=Penicillin,
        lower_is_better=True,  # all three objectives are minimized (yield is negated)
        baseline_value=0.0,  # HV baseline; we score from max_hv, and 0 < max_hv holds
        encodings=(Encoding.NATIVE, Encoding.UNIT),
        context=_PENICILLIN_CONTEXT,
        param_specs=param_specs,
        objective_names=["neg_penicillin_yield", "co2", "ferment_time"],
    )
