# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Constrained Hartmann (6-D, 1 constraint) -- a constrained single-objective
benchmark (the classic Hartmann-6 objective plus a norm ball constraint
||x|| <= 1). Auto-classifies as ``constrained_soo``."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

CONSTRAINED_HARTMANN6: BoTorchProblem = BoTorchProblem(
    key="constrained_hartmann6",
    num_trials=100,
    test_problem_class="ConstrainedHartmann",
    test_problem_kwargs={"dim": 6},
    lower_is_better=True,
    # Not in Ax's BOTORCH_BASELINE_VALUES table -> supply one (feeds only Ax's own
    # score, which we ignore; must be worse than the optimum).
    baseline_value=0.0,
    encodings=(Encoding.NATIVE,),
)
