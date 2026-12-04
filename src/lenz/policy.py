# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Policy — the automation rules as passive config (Sobol init schedule, batch
size, stopping). The agent *is* a live Policy and ignores this; fixed automation
(``step``/``run``) reads it. No behavior here, just the dials."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from lenz.types import Config, Metrics

# v1 evaluator: an in-process callable. Command-based evaluators remain outside
# this interface.
Evaluator = Callable[[Config], Metrics]


@dataclass
class Policy:
    """Automation dials for ``step``/``run`` — batch size, stopping budget, and
    optional acqf-optimizer effort.

    The Sobol warm-up is owned by the frame's ``Shelf`` (``n_init`` defaults to the
    space dimension, ``sobol_seed`` to 42) and served by ``Frame.suggest`` — there
    is one Sobol path. ``n_init`` / ``seed`` here are *optional overrides*: when set,
    ``step`` writes them onto the frame's Shelf before suggesting; left ``None`` the
    Shelf defaults apply.
    """

    q: int = 1  # batch size per model step
    max_trials: int = 20  # stopping budget (observed trials)
    n_init: int | None = None  # override Shelf.n_init (None → space dim)
    seed: int | None = None  # override Shelf.sobol_seed (None → 42)
    # acqf-optimizer effort; None inherits the Ax defaults (20 / 1024).
    num_restarts: int | None = None
    raw_samples: int | None = None
