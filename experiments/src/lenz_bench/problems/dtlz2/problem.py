# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""DTLZ2 (6-D, 2 objectives) -- a scalable no-prior multi-objective benchmark.

BoTorch's DTLZ2 on ``[0, 1]^6``: a concave (spherical) Pareto front
(``sum_i f_i^2 = 1``) with a sum-of-squares g-function whose optimum pins the
last k = dim - m + 1 coordinates to 0.5 while the first sweeps the front. Both
objectives are minimized. ``num_objectives``/``_ref_point``/``_max_hv`` make the
wrapper auto-classify this as a ``moo`` problem (hypervolume-scored).

There is no domain context to give, so it runs NATIVE (baselines) + UNIT (the
no-prior SARA arm); objectives are the generic ``y0``/``y1``.
"""

from __future__ import annotations

from botorch.test_functions.multi_objective import DTLZ2
from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

DTLZ2_6D: BoTorchProblem = BoTorchProblem(
    key="dtlz2",
    num_trials=60,
    test_problem_class=DTLZ2,
    test_problem_kwargs={"dim": 6, "num_objectives": 2},
    lower_is_better=True,  # DTLZ2 minimizes both objectives
    # Explicit baseline HV (worse than any front) -- DTLZ2@6 isn't in Ax's
    # BOTORCH_BASELINE_VALUES table, and we score by HV ourselves anyway.
    baseline_value=0.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
