# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Styblinski-Tang (10-D) -- SEPARABLE multimodal (min -39.166*d). A *control*:
the sum-of-per-dim structure means coordinate descent should solve it dim-by-dim,
so no-surrogate is expected to keep up here (unlike the non-separable synthetics)."""

from __future__ import annotations

from lenz_bench.encoding import Encoding
from lenz_bench.problem import BoTorchProblem

STYBLINSKI10: BoTorchProblem = BoTorchProblem(
    key="styblinski10",
    num_trials=150,
    test_problem_class="StyblinskiTang",
    test_problem_kwargs={"dim": 10},
    lower_is_better=True,
    baseline_value=0.0,
    encodings=(Encoding.NATIVE, Encoding.UNIT),
)
