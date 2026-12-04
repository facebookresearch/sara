# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Lenz — a Bayesian optimization backend built for agentic use.

The agent *is* the policy: drive ``Frame`` directly (suggest/observe/predict +
on-the-fly mutators), or use the thin ``Policy``/``run`` automation.

Public names are exported **lazily** (PEP 562): importing ``lenz`` or a submodule
like ``lenz.adapters.entry`` must not pull in torch/botorch.
The ML stack is imported only when a heavy name (``Frame``, ``Space``, …) is
actually accessed, so the warm-daemon client stays import-light.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from lenz.contract import __version__ as __version__  # noqa: F401

# These are for the type checker and IDEs only; the names are actually served at
# runtime by __getattr__ below (lazily), so flake8 can't see them as "used".
if TYPE_CHECKING:
    from lenz.frame import Frame  # noqa: F401
    from lenz.policy import Evaluator, Policy  # noqa: F401
    from lenz.run import run, step  # noqa: F401
    from lenz.space import Space  # noqa: F401
    from lenz.state import load, save  # noqa: F401
    from lenz.types import (  # noqa: F401
        Choice,
        Config,
        Constraint,
        KernelPolicy,
        Metrics,
        Objective,
        OutcomeDataset,
        OutcomeObservation,
        Prediction,
        Range,
        Shelf,
        Suggestion,
        Trial,
    )

# name -> (module, attribute), resolved on first access by __getattr__ below.
_LAZY: dict[str, tuple[str, str]] = {
    "Frame": ("lenz.frame", "Frame"),
    "Space": ("lenz.space", "Space"),
    "Policy": ("lenz.policy", "Policy"),
    "Evaluator": ("lenz.policy", "Evaluator"),
    "run": ("lenz.run", "run"),
    "step": ("lenz.run", "step"),
    "load": ("lenz.state", "load"),
    "save": ("lenz.state", "save"),
    "Choice": ("lenz.types", "Choice"),
    "Config": ("lenz.types", "Config"),
    "Constraint": ("lenz.types", "Constraint"),
    "KernelPolicy": ("lenz.types", "KernelPolicy"),
    "Metrics": ("lenz.types", "Metrics"),
    "Objective": ("lenz.types", "Objective"),
    "OutcomeDataset": ("lenz.types", "OutcomeDataset"),
    "OutcomeObservation": ("lenz.types", "OutcomeObservation"),
    "Prediction": ("lenz.types", "Prediction"),
    "Range": ("lenz.types", "Range"),
    "Shelf": ("lenz.types", "Shelf"),
    "Suggestion": ("lenz.types", "Suggestion"),
    "Trial": ("lenz.types", "Trial"),
}

__all__ = sorted([*_LAZY, "__version__"])


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'lenz' has no attribute '{name}'")
    import importlib

    return getattr(importlib.import_module(target[0]), target[1])
