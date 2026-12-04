# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Branin (2-D) -- the canonical low-dim single-objective benchmark."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

BRANIN: BoTorchProblem = BoTorchProblem(
    key="branin",
    num_trials=50,
    test_problem_class="Branin",
    lower_is_better=True,
    baseline_value=10.93,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
