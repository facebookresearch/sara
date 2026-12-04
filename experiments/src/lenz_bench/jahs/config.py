# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Translate the public numeric JAHS space to its native configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

_ACTIVATIONS: tuple[str, ...] = ("ReLU", "Hardswish", "Mish")


def _categorical_int(
    params: Mapping[str, object], name: str, choices: Sequence[int]
) -> int:
    raw = params[name]
    if not isinstance(raw, (int, float)) or float(raw) != int(raw):
        raise ValueError(f"{name} must be one of {list(choices)}, got {raw!r}")
    value = int(raw)
    if value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got {value}")
    return value


def official_config(params: Mapping[str, object]) -> dict[str, object]:
    """Translate the public numeric search space to JAHS's native config."""
    config: dict[str, object] = {
        "Activation": _ACTIVATIONS[
            _categorical_int(params, "Activation", range(len(_ACTIVATIONS)))
        ],
        "LearningRate": float(params["LearningRate"]),
        "N": _categorical_int(params, "N", [1, 3, 5]),
        "Optimizer": "SGD",
        "Resolution": float(params["Resolution"]),
        "TrivialAugment": bool(_categorical_int(params, "TrivialAugment", [0, 1])),
        "W": _categorical_int(params, "W", [4, 8, 16]),
        "WeightDecay": float(params["WeightDecay"]),
    }
    for index in range(1, 7):
        name = f"Op{index}"
        config[name] = _categorical_int(params, name, range(5))
    return config
