# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Michalewicz (5-D) -- steep ridges over large near-flat plateaus (min ~-4.6877
at d=5). Almost no local gradient off the ridges, so 1-D screening has nothing to
follow. (BoTorch tabulates the optimal value for d in {2,5,10}.)"""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

MICHALEWICZ5: BoTorchProblem = BoTorchProblem(
    key="michalewicz5",
    num_trials=100,
    test_problem_class="Michalewicz",
    test_problem_kwargs={"dim": 5},
    lower_is_better=True,
    baseline_value=0.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
