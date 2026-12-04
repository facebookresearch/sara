# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Ackley (10-D) -- higher-dim single-objective benchmark (global min 0)."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

ACKLEY10: BoTorchProblem = BoTorchProblem(
    key="ackley10",
    num_trials=150,
    test_problem_class="Ackley",
    test_problem_kwargs={"dim": 10},
    lower_is_better=True,
    baseline_value=20.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
