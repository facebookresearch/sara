# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Import-light public grammar constants for Lenz kernel expressions."""

from __future__ import annotations

from typing import Literal


KernelKind = Literal["matern", "rbf", "categorical"]
KernelOperator = Literal["add", "product"]

SUPPORTED_KERNEL_KINDS: tuple[KernelKind, ...] = (
    "matern",
    "rbf",
    "categorical",
)
SUPPORTED_KERNEL_OPERATORS: tuple[KernelOperator, ...] = ("add", "product")
SUPPORTED_MATERN_NU: tuple[float, ...] = (0.5, 1.5, 2.5)
DEFAULT_MATERN_NU = 2.5
