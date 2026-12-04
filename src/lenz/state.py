# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""State persistence — the Frame's serializable snapshot.

Persists the source of truth only: the space spec, model-only initial datasets,
the raw trial log, the current config, and mutation events. The fitted model and
its Cholesky are never serialized; they are a derived lazy cache.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from lenz.acquisition_contract import (
    DEFAULT_MULTI_OBJECTIVE_ACQF,
    DEFAULT_SINGLE_OBJECTIVE_ACQF,
    MULTI_OBJECTIVE_ACQFS,
)
from lenz.contract import __version__
from lenz.frame import Frame
from lenz.space import Space
from lenz.types import (
    Constraint,
    Event,
    FAILED,
    FAILURE_KIND_OTHER,
    KernelPolicy,
    Objective,
    OutcomeDataset,
    OutcomeObservation,
    Shelf,
    Trial,
)

_VERSION = 8


def frame_to_dict(frame: Frame) -> dict[str, Any]:
    """Serialize a Frame to a JSON-friendly dict (space, trials, config, events)."""
    return {
        "version": _VERSION,
        "lenz_version": __version__,
        "space": frame.space.to_spec(),
        "config": asdict(frame.config),
        "initial_datasets": {
            metric: asdict(dataset)
            for metric, dataset in frame.initial_datasets.items()
        },
        "trials": [asdict(t) for t in frame.trials],
        "events": [asdict(e) for e in frame.events],
    }


def frame_from_dict(data: dict[str, Any]) -> Frame:
    """Rebuild a Frame from ``frame_to_dict`` output. The model is not restored —
    it refits lazily on first use."""
    space = Space.from_spec(data["space"])
    cfg = dict(data["config"])
    cfg["constraints"] = [Constraint(**c) for c in cfg.get("constraints", [])]
    objectives = [Objective(**o) for o in cfg.get("objectives", [])]
    # pre-collapse snapshots stored a scalar objective/minimize rather than a
    # list; fold them into the objectives list and drop the dead keys.
    legacy_objective = cfg.pop("objective", None)
    legacy_minimize = cfg.pop("minimize", None)
    if not objectives and legacy_objective is not None:
        objectives = [Objective(legacy_objective, bool(legacy_minimize))]
    cfg["objectives"] = objectives
    version = int(data.get("version", 1))
    if version < 5:
        legacy_acqf = str(cfg.get("acqf", "noisy_logei")).lower()
        if len(objectives) > 1:
            cfg["acqf"] = {
                "ehvi": "logehvi",
                "qlogehvi": "logehvi",
                "nehvi": DEFAULT_MULTI_OBJECTIVE_ACQF,
                "noisy_logei": DEFAULT_MULTI_OBJECTIVE_ACQF,
            }.get(
                legacy_acqf,
                legacy_acqf
                if legacy_acqf in MULTI_OBJECTIVE_ACQFS
                else DEFAULT_MULTI_OBJECTIVE_ACQF,
            )
        elif legacy_acqf == "noisy_logei" or (
            cfg["constraints"] and legacy_acqf not in ("logei", "lognei", "sobol")
        ):
            cfg["acqf"] = DEFAULT_SINGLE_OBJECTIVE_ACQF
    if version < 6 and str(cfg.get("acqf", "")).lower() == "pi":
        cfg["acqf"] = "qpi"
    cfg.setdefault("tracked_metrics", [])
    raw_kernel = cfg.get("kernel")
    cfg["kernel"] = (
        KernelPolicy(
            default=raw_kernel.get("default"),
            by_outcome=dict(raw_kernel.get("by_outcome", {})),
        )
        if raw_kernel is not None
        else None
    )
    raw_datasets = data.get("initial_datasets", {})
    initial_datasets = {
        metric: OutcomeDataset(
            observations=[
                OutcomeObservation(**observation)
                for observation in dataset.get("observations", [])
            ],
            source=dataset.get("source"),
        )
        for metric, dataset in raw_datasets.items()
    }
    frame = Frame(space, Shelf(**cfg), initial_datasets=initial_datasets)
    trials: list[Trial] = []
    for raw_trial in data["trials"]:
        trial = dict(raw_trial)
        if trial.get("status") == FAILED and trial.get("failure_kind") is None:
            trial["failure_kind"] = FAILURE_KIND_OTHER
        else:
            trial.setdefault("failure_kind", None)
        trials.append(Trial(**trial))
    frame._trials = trials
    frame._events = [Event(**e) for e in data["events"]]
    return frame


def save(frame: Frame, path: str | Path) -> None:
    """Write a Frame's snapshot to ``path`` as JSON."""
    Path(path).write_text(json.dumps(frame_to_dict(frame), indent=2) + "\n")


def load(path: str | Path) -> Frame:
    """Load a Frame from a JSON snapshot written by ``save`` (refits on use)."""
    return frame_from_dict(json.loads(Path(path).read_text()))
