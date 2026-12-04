# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Durable append-only records of oracle evaluation attempts."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast


def append_evaluation(
    log_path: Path,
    evaluation_id: int,
    config: Mapping[str, float],
    result: Mapping[str, float] | None,
) -> None:
    """Persist one reserved evaluation before its response reaches the agent."""
    record: dict[str, object] = {
        "i": evaluation_id - 1,
        "status": "ok" if result is not None else "failed",
        "config": dict(config),
    }
    if result is not None:
        record["result"] = dict(result)
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = log_path.with_name(f"{log_path.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        with log_path.open("a") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())


def read_evaluations(log_path: Path) -> list[dict[str, Any]]:
    """Read and validate an oracle JSONL ledger in evaluation order."""
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(log_path.read_text().splitlines(), start=1):
        decoded = json.loads(line)
        if not isinstance(decoded, dict):
            raise ValueError(f"oracle ledger line {line_number} is not an object")
        record = cast(dict[str, Any], decoded)
        if not isinstance(record.get("i"), int):
            raise ValueError(f"oracle ledger line {line_number} has no integer index")
        if record.get("status") not in ("ok", "failed"):
            raise ValueError(f"oracle ledger line {line_number} has invalid status")
        if not isinstance(record.get("config"), dict):
            raise ValueError(f"oracle ledger line {line_number} has no config object")
        if record["status"] == "ok" and not isinstance(record.get("result"), dict):
            raise ValueError(f"oracle ledger line {line_number} has no result object")
        records.append(record)
    return sorted(records, key=lambda record: cast(int, record["i"]))
