# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Hartmann (6-D) -- mid-dim single-objective benchmark."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

HARTMANN6: BoTorchProblem = BoTorchProblem(
    key="hartmann6",
    num_trials=100,
    test_problem_class="Hartmann",
    test_problem_kwargs={"dim": 6},
    lower_is_better=True,
    baseline_value=0.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
