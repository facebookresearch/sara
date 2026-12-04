# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""BenchmarkSpec — what a benchmark handle resolves to: a space, an objective
(name + direction), and (v1) an in-process evaluator. The engine never sees YAML
or shell; resolution happens here."""

from __future__ import annotations

from dataclasses import dataclass

from lenz.policy import Evaluator
from lenz.space import Space


@dataclass
class BenchmarkSpec:
    """What a benchmark handle resolves to: a space, the objective (name +
    direction), and (v1) an in-process evaluator."""

    name: str
    space: Space
    objective: str = "objective"
    minimize: bool = False
    evaluator: Evaluator | None = None
    description: str = ""
