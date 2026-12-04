# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Stateless posterior prediction. Returns (mean, variance) in ORIGINAL metric
units — the model's outcome ``Standardize`` is un-applied by ``posterior``."""

from __future__ import annotations

import torch
from botorch.models.model import Model
from torch import Tensor


def predict(model: Model, X: Tensor) -> tuple[Tensor, Tensor]:
    """Posterior (mean, variance) at ``X``, in original outcome units."""
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(X)
        return posterior.mean, posterior.variance
