# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Evaluator ABI — language-agnostic, reproducible.

The contract for the (deferred) CommandEvaluator: a JSON request (the config) on
stdin → a JSON ``{"metrics": {...}, "status": "ok"}`` result on stdout. v1 runs
no external evaluators (report-in only), but the envelope is pinned and tested so
the seam is stable. In-process Python evaluators
(``lenz.policy.Evaluator``) are the v1 path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from lenz.types import Config, Metrics


@dataclass
class EvalResult:
    """An evaluator's output: a metrics dict and a status (``"ok"`` = success)."""

    metrics: Metrics = field(default_factory=dict)
    status: str = "ok"


def result_to_json(result: EvalResult) -> str:
    """Encode a result as the ABI's stdout JSON."""
    return json.dumps({"metrics": result.metrics, "status": result.status})


def result_from_json(text: str) -> EvalResult:
    """Decode an ABI stdout JSON string into an ``EvalResult``."""
    data = json.loads(text)
    return EvalResult(metrics=data["metrics"], status=data.get("status", "ok"))


def request_to_json(config: Config) -> str:
    """Encode a config as the ABI's stdin JSON request."""
    return json.dumps({"config": config})


def request_from_json(text: str) -> Config:
    """Decode an ABI stdin JSON request into a config dict."""
    return json.loads(text)["config"]
