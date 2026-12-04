# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""step / run — thin conveniences over Frame (sugar, not the focus).

step = one iteration: ``suggest`` (which serves a Sobol warm-up design until the
frame has enough observations to fit, then model-driven candidates), submit,
evaluate via the caller's evaluator, then observe or fail. run = loop step to the
budget. There is a single Sobol path — the one inside ``Frame.suggest`` — so the
Loop and the agent behave identically during warm-up. The agent ignores these and
drives Frame directly.
"""

from __future__ import annotations

from lenz.frame import Frame
from lenz.policy import Evaluator, Policy
from lenz.types import OBSERVED, Trial


def step(frame: Frame, evaluator: Evaluator, policy: Policy) -> Trial:
    """One iteration: ``suggest`` a point (Sobol warm-up or model-driven, decided by
    the frame's warm-up size), submit it, evaluate it, and resolve it as observed or
    failed. ``policy.n_init`` / ``policy.seed``, if set, override the frame's warm-up
    size / Sobol seed for this run."""
    if policy.n_init is not None:
        frame.config.n_init = policy.n_init
    if policy.seed is not None:
        frame.config.sobol_seed = policy.seed
    suggestion = frame.suggest(
        q=1, num_restarts=policy.num_restarts, raw_samples=policy.raw_samples
    )[0]
    frame.submit(suggestion.config)
    try:
        metrics = evaluator(suggestion.config)
    except Exception:
        frame.fail(suggestion.config)
        raise
    return frame.observe(suggestion.config, metrics)


def run(frame: Frame, evaluator: Evaluator, policy: Policy) -> Frame:
    """Loop ``step`` until ``policy.max_trials`` observed trials. Returns the frame."""
    while _n_observed(frame) < policy.max_trials:
        step(frame, evaluator, policy)
    return frame


def _n_observed(frame: Frame) -> int:
    return len([t for t in frame.trials if t.status == OBSERVED])
