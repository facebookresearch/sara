# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Operation log — one JSONL row per lenz call, for post-run statistics.

On by default; set ``LENZ_OPLOG=0`` (or ``false``, ``no``, or ``off``) to turn it
off for a run. Every logged call routed through ``cli.dispatch`` appends one line
to ``<state_dir>/lenz_ops.jsonl``, recording the command, a summarized view of
its arguments, ok/error, the server-side compute time, the trial-count breakdown,
and a compact per-command result summary.

The seam is ``cli.dispatch``, which both transports (the warm daemon and the
in-process fallback) funnel through, so the log captures every invocation —
including unknown commands and bad arguments that never reach a handler. Nothing
is filtered at write time; filter in post-processing.

Invariants and assumptions:
- The log path is derived from ``--state`` so it lands in the run's sandbox
  directory. ``--state`` is absolute on the warm path (the client rewrites it
  before the server sees it) and may be relative on the cold path, so it is
  abspath'd here.
- Sequence numbers are seeded from the file's existing line count, so they stay
  continuous across a daemon restart (idle shutdown) and across transports.
- Transport is a per-process constant: the daemon server sets it once at startup;
  every other entry path is in-process.
- There is a single writer per study (one warm server per state file, its accept
  loop single-threaded; the cold path is one call per process), so appends never
  interleave.
- Recording must never break the call it records — ``record`` swallows its own
  errors.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TYPE_CHECKING

from lenz.contract import __version__

if TYPE_CHECKING:
    import argparse

_LOG_NAME = "lenz_ops.jsonl"
_CAP = 10  # above this many items, log a count instead of the blob

_transport: str = "in_process"
_seq_counts: dict[str, int] = {}


def enabled() -> bool:
    """True unless ``LENZ_OPLOG`` explicitly disables operation logging."""
    return os.environ.get("LENZ_OPLOG", "").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def set_transport(name: str) -> None:
    """Record which transport this process serves calls over. The daemon server
    calls this once at startup; the default (in-process) covers every other path."""
    global _transport
    _transport = name


def log_path(state: str) -> Path:
    """The op-log file for a run: a sibling of its (absolutized) state file."""
    return Path(os.path.abspath(state)).parent / _LOG_NAME


def trials_block(state: str) -> dict[str, int] | None:
    """Trial-status counts read straight from the persisted state JSON (no Frame
    rebuild, no torch). ``None`` when the state file is absent or unreadable."""
    try:
        data = json.loads(Path(os.path.abspath(state)).read_text())
        statuses = [t.get("status") for t in data.get("trials", [])]
    except (OSError, ValueError):
        return None
    return {
        "total": len(statuses),
        "observed": statuses.count("observed"),
        "submitted": statuses.count("submitted"),
        "failed": statuses.count("failed"),
        "withdrawn": statuses.count("withdrawn"),
    }


def summarize_args(command: str, args: "argparse.Namespace") -> dict[str, Any]:
    """A compact, capped view of a command's parsed arguments — big blobs (spaces,
    config batches) become counts; small ones (a single config, a bounds box) are
    kept verbatim. Commands not in the table (``pareto``/``trials``/``status``)
    take only ``--state``, so their arg view is empty."""

    def g(name: str) -> Any:
        return getattr(args, name, None)

    fn = _ARG_SUMMARIZERS.get(command)
    return fn(g) if fn else {}


def _args_create(g: Callable[[str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if g("benchmark"):
        out["benchmark"] = g("benchmark")
    if g("space"):
        out["space"] = _space_summary(json.loads(g("space")))
    if g("objectives"):
        out["objectives"] = json.loads(g("objectives"))
    if g("constraints"):
        out["constraints"] = json.loads(g("constraints"))
    if g("tracked_metrics"):
        out["tracked_metrics"] = json.loads(g("tracked_metrics"))
    if g("kernel"):
        out["kernel"] = json.loads(g("kernel"))
    out["acqf"] = g("acqf")
    out["seed"] = g("seed")
    return out


def _args_suggest(g: Callable[[str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"q": g("q")}
    if g("acqf"):
        out["acqf"] = g("acqf")
    if g("beta") is not None:
        out["beta"] = g("beta")
    if g("bounds"):
        out["bounds"] = json.loads(g("bounds"))
    if g("around") is not None:
        out["around"] = json.loads(g("around")) if g("around") else None
        out["radius"] = g("radius")
        if g("around_shape"):
            out["shape"] = g("around_shape")
    return out


def _args_point(g: Callable[[str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"config": json.loads(g("config"))}
    if g("metrics"):
        out["metrics"] = json.loads(g("metrics"))
    return out


def _args_trial_id(g: Callable[[str], Any]) -> dict[str, Any]:
    return {"trial_id": g("trial_id")}


def _args_predict(g: Callable[[str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(json.loads(g("configs")))}
    if g("metrics"):
        out["metrics"] = json.loads(g("metrics"))
    return out


def _args_score(g: Callable[[str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(json.loads(g("configs")))}
    if g("acqf"):
        out["acqf"] = g("acqf")
    return out


def _args_incumbent(g: Callable[[str], Any]) -> dict[str, Any]:
    return {"in_bounds": bool(g("in_bounds"))}


def _args_diagnostics(g: Callable[[str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if g("num_sobol") is not None:
        out["num_sobol"] = g("num_sobol")
    if g("outcome"):
        out["outcome"] = g("outcome")
    return out


def _args_set_acqf(g: Callable[[str], Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"acqf": g("acqf")}
    if g("beta") is not None:
        out["beta"] = g("beta")
    return out


def _args_json_field(field: str) -> Callable[[Callable[[str], Any]], dict[str, Any]]:
    """A summarizer for a ``set-*`` command that echoes one JSON field verbatim."""

    def summarize(g: Callable[[str], Any]) -> dict[str, Any]:
        return {field: json.loads(g(field))}

    return summarize


def _args_set_kernel(g: Callable[[str], Any]) -> dict[str, Any]:
    return {
        "outcome": g("outcome"),
        "kernel": json.loads(g("kernel")),
        "dry_run": bool(g("dry_run")),
    }


def _args_status(g: Callable[[str], Any]) -> dict[str, Any]:
    return {
        name: value
        for name, value in {
            "kernel": bool(g("kernel")),
            "outcomes": bool(g("outcomes")),
            "trials": bool(g("trials")),
            "outcome": g("outcome"),
        }.items()
        if value
    }


_ARG_SUMMARIZERS: dict[str, Callable[[Callable[[str], Any]], dict[str, Any]]] = {
    "create": _args_create,
    "suggest": _args_suggest,
    "submit": _args_point,
    "observe": _args_point,
    "fail": _args_point,
    "withdraw": _args_trial_id,
    "predict": _args_predict,
    "score": _args_score,
    "incumbent": _args_incumbent,
    "diagnostics": _args_diagnostics,
    "status": _args_status,
    "set-acqf": _args_set_acqf,
    "set-bounds": _args_json_field("bounds"),
    "set-kernel": _args_set_kernel,
    "set-tracked-metrics": _args_json_field("metrics"),
    "set-objectives": _args_json_field("objectives"),
    "set-constraints": _args_json_field("constraints"),
}

# Reads/mutations whose result is a fixed field-pick from the envelope result.
_RESULT_FIELDS: dict[str, tuple[str, ...]] = {
    "create": ("objective", "minimize", "is_moo", "acqf", "sobol_seed"),
    "submit": ("trial_id", "status"),
    "observe": ("trial_id", "status"),
    "fail": ("trial_id", "status"),
    "withdraw": ("trial_id", "status"),
    "incumbent": ("config", "metrics", "status"),
    "set-acqf": ("acqf",),
    "set-bounds": ("bounds",),
    "set-kernel": ("changed", "saved", "outcome", "source", "kernel"),
    "set-tracked-metrics": ("changed", "tracked_metrics"),
    "set-objectives": ("objectives", "is_moo"),
    "set-constraints": ("constraints",),
}
# Reads whose result is a list we collapse to a count.
_RESULT_COUNT = frozenset({"predict", "score", "pareto", "trials"})


def summarize_result(command: str, result: Any) -> Any:
    """A compact per-command view of the envelope's result. ``diagnostics`` is
    logged whole; list-returning reads collapse to a count; the rest keep the few
    fields worth doing statistics on."""
    if command in _RESULT_FIELDS:
        return {k: result.get(k) for k in _RESULT_FIELDS[command]}
    if command in _RESULT_COUNT:
        return {"n": len(result)}
    if command == "suggest":
        out: dict[str, Any] = {
            "n": len(result),
            "acqf": result[0].get("acqf") if result else None,
        }
        if len(result) <= _CAP:
            out["configs"] = [s.get("config") for s in result]
        return out
    if command == "diagnostics":
        return result  # logged whole, per design
    if command == "status":
        return {}
    return result


def error_info(message: str) -> dict[str, str]:
    """Split an error envelope's message into a type, a coarse bucket, and the
    human message. Buckets are deliberately coarse (by exception type, plus the
    two structural failures); the verbatim message is kept so post-processing can
    refine the taxonomy without re-running anything."""
    if message.startswith("unknown command"):
        return {
            "type": "UnknownCommand",
            "bucket": "unknown_command",
            "message": message,
        }
    if message == "invalid arguments":
        return {"type": "ArgumentError", "bucket": "bad_args", "message": message}
    etype, sep, rest = message.partition(": ")
    if not sep:
        return {"type": "Error", "bucket": "other", "message": message}
    bucket = "bad_json" if etype == "JSONDecodeError" else _snake(etype)
    return {"type": etype, "bucket": bucket, "message": rest}


def record(
    argv: list[str],
    args: "argparse.Namespace | None",
    envelope: dict[str, Any],
    compute_ms: float,
) -> None:
    """Append one row for a completed call. Self-protecting: any failure here is
    swallowed so telemetry can never break the call it records."""
    try:
        state = _state_from_argv(argv)
        if state is None:
            return  # nothing to key the log on
        command = envelope.get("command", argv[0] if argv else "<none>")
        is_ok = bool(envelope.get("ok"))
        row: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "seq": _next_seq(log_path(state)),
            "command": command,
            "args": (
                summarize_args(command, args)
                if args is not None
                else {"raw": _strip_state(argv)}
            ),
            "ok": is_ok,
            "compute_ms": round(compute_ms, 3),
            "transport": _transport,
            "trials": trials_block(state),
            "result": summarize_result(command, envelope.get("result"))
            if is_ok
            else None,
            "error": (
                None
                if is_ok
                else {
                    **error_info(envelope.get("error", "")),
                    "code": envelope.get("error_code", "error"),
                    "details": envelope.get("details"),
                }
            ),
        }
        if command == "create":
            row["lenz_version"] = __version__
        with open(log_path(state), "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:
        # Telemetry must never break the call it records.
        pass


def _space_summary(spec: Any) -> Any:
    if isinstance(spec, dict) and len(spec) > _CAP:
        return {"n_dims": len(spec)}
    return spec


def _snake(name: str) -> str:
    out: list[str] = []
    for i, ch in enumerate(name):
        if ch.isupper() and i and not name[i - 1].isupper():
            out.append("_")
        out.append(ch.lower())
    return "".join(out)


def _state_from_argv(argv: list[str]) -> str | None:
    for i, a in enumerate(argv):
        if a == "--state" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--state="):
            return a[len("--state=") :]
    return None


def _strip_state(argv: list[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == "--state":
            skip = True
            continue
        if a.startswith("--state="):
            continue
        out.append(a)
    return out


def _next_seq(path: Path) -> int:
    key = str(path)
    if key not in _seq_counts:
        try:
            with open(path) as f:
                _seq_counts[key] = sum(1 for _ in f)
        except OSError:
            _seq_counts[key] = 0
    _seq_counts[key] += 1
    return _seq_counts[key]
