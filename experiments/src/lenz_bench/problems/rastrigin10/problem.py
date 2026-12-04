# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Rastrigin (10-D) -- a regular lattice of local minima on a bowl (global min 0).
Coordinate descent gets trapped in a cell; global exploration is required."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

RASTRIGIN10: BoTorchProblem = BoTorchProblem(
    key="rastrigin10",
    num_trials=150,
    test_problem_class="Rastrigin",
    test_problem_kwargs={"dim": 10},
    lower_is_better=True,
    baseline_value=150.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
