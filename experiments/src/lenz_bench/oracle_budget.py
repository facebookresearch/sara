# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Cross-process budget reservation for oracle evaluations."""

from __future__ import annotations

import fcntl
from pathlib import Path


def reserve(count_path: Path, budget: int) -> int | None:
    """Atomically reserve and return a one-based evaluation id."""
    lock_path = count_path.with_name(f"{count_path.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        used = int(count_path.read_text()) if count_path.exists() else 0
        if used >= budget:
            return None
        evaluation_id = used + 1
        count_path.write_text(str(evaluation_id))
        return evaluation_id
