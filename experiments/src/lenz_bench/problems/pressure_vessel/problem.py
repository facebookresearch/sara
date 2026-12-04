# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Pressure Vessel (4-D, 4 constraints) -- a constrained single-objective
benchmark. Its ``num_constraints``/``worst_feasible_value`` make the wrapper
auto-classify this as ``constrained_soo``. ``baseline_value`` is left to Ax's
lookup table (the constrained problems use a worst-feasible fallback)."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

PRESSURE_VESSEL: BoTorchProblem = BoTorchProblem(
    key="pressure_vessel",
    num_trials=100,
    test_problem_class="PressureVessel",
    lower_is_better=True,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
