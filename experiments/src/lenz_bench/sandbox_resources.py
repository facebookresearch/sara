# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Versioned reference bundles staged into a SARA sandbox."""

from __future__ import annotations

import hashlib
import os
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

_REFERENCE_BUNDLES: dict[str, tuple[tuple[str, str], ...]] = {
    "empty": (),
    "turbo-paper": (
        (
            "turbo/scalable_global_optimization_via_local_bayesian_optimization.pdf",
            "reference.pdf",
        ),
    ),
}

_EVALUATE_ONLY_EXTENSION = "evaluate_only.ts"


def reference_bundle_names() -> tuple[str, ...]:
    return tuple(sorted(_REFERENCE_BUNDLES))


def stage_reference_bundle(
    sandbox: Path,
    bundle: str,
    resource_root: Traversable | None = None,
) -> dict[str, str]:
    """Copy a named bundle into ``sandbox/references`` and return SHA-256s."""
    if bundle not in _REFERENCE_BUNDLES:
        raise ValueError(
            f"unknown reference bundle '{bundle}'; have {reference_bundle_names()}"
        )

    # Reference documents are not distributed; point LENZ_BENCH_RESOURCES at a
    # directory holding the bundle's relative paths (e.g. turbo/<paper>.pdf).
    supplied = os.environ.get("LENZ_BENCH_RESOURCES")
    root = resource_root or (
        Path(supplied) if supplied else files("lenz_bench").joinpath("benchmark_resources")
    )
    references = sandbox / "references"
    references.mkdir()
    hashes: dict[str, str] = {}
    for relative, sandbox_name in _REFERENCE_BUNDLES[bundle]:
        source = root.joinpath(*Path(relative).parts)
        if not source.is_file():
            raise FileNotFoundError(f"missing benchmark reference: {source}")
        destination = references / sandbox_name
        if destination.exists():
            raise FileExistsError(f"duplicate sandbox reference: {destination.name}")
        destination.write_bytes(source.read_bytes())
        hashes[f"references/{destination.name}"] = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()
    return hashes


def stage_evaluate_only_extension(
    sandbox: Path, resource_root: Traversable | None = None
) -> Path:
    """Stage the packaged evaluate-only Pi extension into ``sandbox``."""
    root = resource_root or files("lenz_bench").joinpath("pi_extensions")
    source = root.joinpath(_EVALUATE_ONLY_EXTENSION)
    if not source.is_file():
        raise FileNotFoundError(f"missing evaluate-only extension: {source}")
    destination = sandbox / _EVALUATE_ONLY_EXTENSION
    if destination.exists():
        raise FileExistsError(f"duplicate sandbox extension: {destination.name}")
    destination.write_bytes(source.read_bytes())
    return destination
