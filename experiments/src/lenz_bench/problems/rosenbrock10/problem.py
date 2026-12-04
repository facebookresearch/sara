# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Rosenbrock (10-D) -- deceptive narrow curved valley (global min 0). Coordinate
descent zigzags along the banana valley; a GP models it. Shifted per seed."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

ROSENBROCK10: BoTorchProblem = BoTorchProblem(
    key="rosenbrock10",
    num_trials=150,
    test_problem_class="Rosenbrock",
    test_problem_kwargs={"dim": 10},
    lower_is_better=True,
    baseline_value=1.0e6,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
