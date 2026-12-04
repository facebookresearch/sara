# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Branin-Currin (2-D, 2 objectives) -- the canonical multi-objective benchmark.

The BoTorch class lives in ``multi_objective`` (not ``synthetic``), so it is
passed as a class. Its ``num_objectives``/``_ref_point``/``max_hv`` make the
wrapper auto-classify this as a ``moo`` problem.
"""

from __future__ import annotations

from botorch.test_functions.multi_objective import BraninCurrin
from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

BRANIN_CURRIN: BoTorchProblem = BoTorchProblem(
    key="branin_currin",
    num_trials=60,
    test_problem_class=BraninCurrin,
    lower_is_better=True,
    encodings=(Encoding.NATIVE,),
)
