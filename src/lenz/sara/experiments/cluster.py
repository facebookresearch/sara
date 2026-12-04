#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema

"""Stand-in asynchronous job runner for the lenz parallel-batch demo.

Turns the synchronous experiment (``train_run.py``) into launch + poll, so the
agent experiences real *asynchronous* feedback: jobs go in flight and their
results land later, out of order. lenz already models this — ``submit`` puts a
config in flight (``X_pending``); ``observe`` resolves it when the result arrives.
This is the experiment side that produces the deferred result.

    cluster.py launch '<config json>'   # start a run; returns a job id immediately
    cluster.py poll [--wait]            # report finished runs (--wait blocks for >=1)

A job's metric is computed at launch but **hidden** until its duration elapses, so
no background processes are needed — "running" is just a reveal-time on a file.
Durations are deterministic per config (reproducible) and vary across configs, so a
batch finishes out of order. Jobs live as JSON under ./jobs/ in the current
directory, alongside the lenz state. `poll` reports each finished job once.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

from lenz.sara.experiments.train_run import train_run

JOBS_DIR = "jobs"
# Per-job duration range. Kept well above a single ~6s `lenz` call so a job stays
# genuinely in flight while the agent launches the rest of the batch and works.
MIN_S, MAX_S = 20.0, 80.0
MAX_WAIT_S = 90.0  # cap on one blocking poll (> MAX_S, so --wait always returns >=1)


def _duration(config: dict[str, float]) -> float:
    """Deterministic per-config duration in [MIN_S, MAX_S] — reproducible, and
    different across configs so a batch matures out of order."""
    key = json.dumps(config, sort_keys=True).encode()
    h = int(hashlib.sha256(key).hexdigest()[:8], 16)
    return MIN_S + (h % 1000) / 1000.0 * (MAX_S - MIN_S)


def _job_files() -> list[str]:
    if not os.path.isdir(JOBS_DIR):
        return []
    return [
        os.path.join(JOBS_DIR, f)
        for f in sorted(os.listdir(JOBS_DIR))
        if f.endswith(".json")
    ]


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _save(job: dict) -> None:
    with open(os.path.join(JOBS_DIR, f"{job['job_id']}.json"), "w") as f:
        json.dump(job, f)


def launch(config: dict[str, float]) -> dict:
    os.makedirs(JOBS_DIR, exist_ok=True)
    job_id = f"j{len(_job_files()) + 1}"
    duration = _duration(config)
    job = {
        "job_id": job_id,
        "config": config,
        "metrics": train_run(config),  # computed now, revealed at ready_at
        "ready_at": time.time() + duration,
        "collected": False,
    }
    _save(job)
    return {"job_id": job_id, "config": config, "eta_s": round(duration, 1)}


def _pending_jobs() -> list[dict]:
    return [
        job for job in (_load(path) for path in _job_files()) if not job["collected"]
    ]


def _wait_for_next(jobs: list[dict]) -> tuple[list[dict], list[dict]]:
    running = [job for job in jobs if job["ready_at"] > time.time()]
    if not running:
        return jobs, []

    sleep_for = min(min(job["ready_at"] for job in running) - time.time(), MAX_WAIT_S)
    if sleep_for > 0:
        time.sleep(sleep_for)
    jobs = _pending_jobs()
    return jobs, [job for job in jobs if job["ready_at"] <= time.time()]


def _poll_result(done: list[dict], running: list[dict], now: float) -> dict:
    return {
        "done": [
            {
                "job_id": job["job_id"],
                "config": job["config"],
                "metrics": job["metrics"],
            }
            for job in done
        ],
        "running": [
            {
                "job_id": job["job_id"],
                "eta_s": round(max(0.0, job["ready_at"] - now), 1),
            }
            for job in running
        ],
    }


def poll(wait: bool) -> dict:
    jobs = _pending_jobs()
    done = [job for job in jobs if job["ready_at"] <= time.time()]
    if wait and not done:
        jobs, done = _wait_for_next(jobs)

    for job in done:  # report each finished job exactly once
        job["collected"] = True
        _save(job)

    now = time.time()
    running = [job for job in jobs if not job["collected"] and job["ready_at"] > now]
    return _poll_result(done, running, now)


def main(argv: list[str]) -> int:
    if not argv:
        sys.stderr.write("usage: cluster.py launch '<config json>' | poll [--wait]\n")
        return 2
    if argv[0] == "launch":
        if len(argv) != 2:
            sys.stderr.write("usage: cluster.py launch '<config json>'\n")
            return 2
        print(json.dumps(launch(json.loads(argv[1]))))
        return 0
    if argv[0] == "poll":
        print(json.dumps(poll("--wait" in argv[1:])))
        return 0
    sys.stderr.write(f"unknown command '{argv[0]}'\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
