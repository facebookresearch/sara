# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Same (X, Y, model config) → same fitted model. The invariant that lets the
in-memory model cache key on hash(X, Y, model_cfg) instead of refitting."""

from __future__ import annotations

import unittest

import torch
from lenz.core.model import fit
from lenz.core.predict import predict


class ReproducibilityTest(unittest.TestCase):
    def test_same_inputs_give_same_predictions(self) -> None:
        train_X = torch.linspace(0.0, 1.0, 9, dtype=torch.double).unsqueeze(-1)
        train_Y = torch.sin(6.0 * train_X) + 0.5 * train_X
        bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
        query = torch.linspace(0.0, 1.0, 13, dtype=torch.double).unsqueeze(-1)

        torch.manual_seed(0)
        mean_a, var_a = predict(fit(train_X, train_Y, bounds=bounds), query)
        torch.manual_seed(0)
        mean_b, var_b = predict(fit(train_X, train_Y, bounds=bounds), query)

        self.assertTrue(torch.allclose(mean_a, mean_b))
        self.assertTrue(torch.allclose(var_a, var_b))
