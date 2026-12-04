# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Speed Reducer (7-D, 11 constraints) -- a constrained single-objective gearbox
design benchmark (minimize weight; opt ~2996.35). Native ranges, no shift; its
``num_constraints``/``worst_feasible_value`` auto-classify it as ``constrained_soo``.
Narrow feasible region on active constraints -> hard without modeling feasibility."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

SPEED_REDUCER: BoTorchProblem = BoTorchProblem(
    key="speed_reducer",
    num_trials=100,
    test_problem_class="SpeedReducer",
    lower_is_better=True,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
