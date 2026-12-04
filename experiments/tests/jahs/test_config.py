# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

import importlib
import sys
import unittest

from lenz_bench.jahs.config import official_config


def _numeric_config() -> dict[str, object]:
    return {
        "N": 3,
        "W": 8,
        "Op1": 0,
        "Op2": 1,
        "Op3": 2,
        "Op4": 3,
        "Op5": 4,
        "Op6": 0,
        "Resolution": 0.5,
        "TrivialAugment": 1,
        "Activation": 2,
        "LearningRate": 0.01,
        "WeightDecay": 0.0005,
    }


class OfficialConfigTest(unittest.TestCase):
    def test_training_evaluator_import_does_not_load_ax_or_torch(self) -> None:
        module = importlib.import_module("lenz_bench.jahs.full_training")

        self.assertTrue(hasattr(module, "JahsTrainingEvaluator"))
        self.assertNotIn("ax", sys.modules)
        self.assertNotIn("torch", sys.modules)

    def test_translates_numeric_space_without_benchmark_dependencies(self) -> None:
        self.assertEqual(
            {
                "Activation": "Mish",
                "LearningRate": 0.01,
                "N": 3,
                "Op1": 0,
                "Op2": 1,
                "Op3": 2,
                "Op4": 3,
                "Op5": 4,
                "Op6": 0,
                "Optimizer": "SGD",
                "Resolution": 0.5,
                "TrivialAugment": True,
                "W": 8,
                "WeightDecay": 0.0005,
            },
            official_config(_numeric_config()),
        )

    def test_rejects_fractional_categorical_values(self) -> None:
        config = _numeric_config()
        config["Activation"] = 1.5

        with self.assertRaisesRegex(ValueError, "Activation"):
            official_config(config)
