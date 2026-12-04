# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Griewank (10-D) -- many widespread, regularly distributed local minima, with a
non-separable product term (global min 0). The local ripples mislead 1-D search."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

GRIEWANK10: BoTorchProblem = BoTorchProblem(
    key="griewank10",
    num_trials=150,
    test_problem_class="Griewank",
    test_problem_kwargs={"dim": 10},
    lower_is_better=True,
    baseline_value=200.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
