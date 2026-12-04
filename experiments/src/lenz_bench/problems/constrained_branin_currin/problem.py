# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Constrained Branin-Currin (2-D, 2 objectives, 1 constraint) -- a constrained
multi-objective benchmark, completing the structure matrix (constrained MOO).
Auto-classifies as ``constrained_moo``: the disk constraint restricts the feasible
region of the Branin-Currin Pareto front."""

from __future__ import annotations

from botorch.test_functions.multi_objective import ConstrainedBraninCurrin
from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

CONSTRAINED_BRANIN_CURRIN: BoTorchProblem = BoTorchProblem(
    key="constrained_branin_currin",
    num_trials=60,
    test_problem_class=ConstrainedBraninCurrin,
    lower_is_better=True,
    encodings=(Encoding.NATIVE,),
)
