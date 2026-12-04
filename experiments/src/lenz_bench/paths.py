# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Output locations for the benchmark harness.

Trial logs and figures are written under ``$LENZ_BENCH_ROOT`` (default
``~/lenz_bench``) and never tracked in the repo: versioned run logs to
``runs/``, legacy flat logs to ``results/`` and figures to ``plots/``.
"""

from __future__ import annotations

import os
from pathlib import Path


def bench_root() -> Path:
    """Root for all harness outputs and private oracle state (``LENZ_BENCH_ROOT``)."""
    return Path(os.environ.get("LENZ_BENCH_ROOT", "~/lenz_bench")).expanduser()


_RESULTS = "results"
# Versioned layout: baselines are prompt-independent and shared; each SARA prompt
# variant writes under its own tag. See runs_dir()/baselines_dir()/variant_dir().
_RUNS = "runs"
_PLOTS = "plots"


def results_dir() -> Path:
    """Legacy flat log directory (pre-``runs/`` migration). Kept for the backup
    source and any tool not yet moved to the versioned layout."""
    path = bench_root() / _RESULTS
    path.mkdir(parents=True, exist_ok=True)
    return path


def runs_dir() -> Path:
    """Root of the versioned results layout (``runs/{baselines,v1,v2,...}``)."""
    path = bench_root() / _RUNS
    path.mkdir(parents=True, exist_ok=True)
    return path


def baselines_dir() -> Path:
    """Shared, prompt-independent baseline logs (sobol/ax/llambo).

    ``LENZ_BASELINES_DIR`` overrides the subdir name (default ``baselines``) so a
    noisy re-run can land in e.g. ``baselines-n05`` without clobbering the noiseless
    logs."""
    name = os.environ.get("LENZ_BASELINES_DIR", "baselines")
    path = runs_dir() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def variant_dir(tag: str) -> Path:
    """SARA logs for one prompt variant (e.g. ``v2``, ``v3``)."""
    path = runs_dir() / tag
    path.mkdir(parents=True, exist_ok=True)
    return path


def plots_dir() -> Path:
    """The directory holding rendered figures (created on first use)."""
    path = bench_root() / _PLOTS
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_path(problem: str, method: str, seed: int) -> Path:
    """Canonical path for one (problem, method, seed) trial log."""
    return results_dir() / f"{problem}__{method}__seed{seed}.json"
