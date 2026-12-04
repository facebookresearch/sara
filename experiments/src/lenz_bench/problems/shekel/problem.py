# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Shekel (4-D, m=10) -- 10 "foxhole" decoy minima; the global optimum (-10.5364)
is a narrow basin among the traps. Needle-among-local-minima; local search sticks
in the first foxhole it finds."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

SHEKEL: BoTorchProblem = BoTorchProblem(
    key="shekel",
    num_trials=100,
    test_problem_class="Shekel",
    test_problem_kwargs={"m": 10},
    lower_is_better=True,
    baseline_value=0.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
