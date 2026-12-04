# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under CC BY-NC 4.0. See the LICENSE file
# in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Benchmark handle resolution — name → BenchmarkSpec → a ready Frame."""

from __future__ import annotations

from lenz.bench.registry import get_benchmarks
from lenz.bench.spec import BenchmarkSpec
from lenz.frame import Frame
from lenz.types import Objective, Shelf


def resolve(name: str) -> BenchmarkSpec:
    """Resolve a benchmark name to its ``BenchmarkSpec`` (raises on unknown)."""
    benchmarks = get_benchmarks()
    if name not in benchmarks:
        raise KeyError(f"unknown benchmark '{name}'; available: {sorted(benchmarks)}")
    return benchmarks[name]()


def make_frame(spec: BenchmarkSpec) -> Frame:
    """Build a fresh Frame configured for the benchmark's objective + direction."""
    return Frame(
        spec.space,
        Shelf(objectives=[Objective(spec.objective, spec.minimize)]),
    )
