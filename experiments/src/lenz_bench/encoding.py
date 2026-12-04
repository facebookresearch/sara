# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Search-space encodings shared by every problem.

A problem's objective function is fixed, but the *view* an optimizer gets of the
search space is not. Two encodings:

- ``NATIVE`` -- the real parameter names and bounds. Used by the GP/Sobol
  baselines and by the with-prior agent arm.
- ``UNIT`` -- a neutral ``[0, 1]^d`` cube with anonymous names. The leakage
  shield for LLM arms: it hides the problem's identity (an LLM that recognizes
  Branin by its native bounds would recall the optimum instead of searching)
  while optimizing the identical function -- the cube is mapped back to native
  before evaluation, so values and the optimum are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum


class Encoding(str, Enum):
    """How the search space is presented to an optimizer."""

    NATIVE = "native"
    UNIT = "unit"


def linear_unit_to_native(
    unit: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> list[float]:
    """Map a unit-cube point (clamped to ``[0, 1]``) to native bounds, linearly."""
    return [
        lo + min(1.0, max(0.0, u)) * (hi - lo)
        for u, lo, hi in zip(unit, lower, upper, strict=True)
    ]
