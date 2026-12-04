# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Example benchmark registry — an explicit name→factory map (no decorators /
import side effects). v1 ships Branin and Hartmann6 with in-process evaluators
backed by BoTorch's synthetic test functions."""

from __future__ import annotations

from collections.abc import Callable

import torch
from botorch.test_functions.synthetic import Branin, Hartmann, SyntheticTestFunction
from lenz.bench.names import BRANIN, HARTMANN6
from lenz.bench.spec import BenchmarkSpec
from lenz.policy import Evaluator
from lenz.space import Space
from lenz.types import Config, Metrics, Range


def get_benchmarks() -> dict[str, Callable[[], BenchmarkSpec]]:
    """Name → factory for the built-in example benchmarks (explicit map)."""
    return {BRANIN: _branin, HARTMANN6: _hartmann6}


def _tf_evaluator(
    tf: SyntheticTestFunction, names: list[str], objective: str
) -> Evaluator:
    def evaluate(config: Config) -> Metrics:
        x = torch.tensor([float(config[n]) for n in names], dtype=torch.double)
        return {objective: float(tf(x))}

    return evaluate


def _branin() -> BenchmarkSpec:
    space = Space({"x1": Range(-5.0, 10.0), "x2": Range(0.0, 15.0)})
    return BenchmarkSpec(
        name="branin",
        space=space,
        objective="branin",
        minimize=True,
        evaluator=_tf_evaluator(Branin(), ["x1", "x2"], "branin"),
        description="2-D Branin (global min ~0.3979).",
    )


def _hartmann6() -> BenchmarkSpec:
    names = [f"x{i}" for i in range(6)]
    space = Space({n: Range(0.0, 1.0) for n in names})
    return BenchmarkSpec(
        name="hartmann6",
        space=space,
        objective="hartmann6",
        minimize=True,
        evaluator=_tf_evaluator(Hartmann(dim=6), names, "hartmann6"),
        description="6-D Hartmann (global min ~-3.322).",
    )
