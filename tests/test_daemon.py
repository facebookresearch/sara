# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for lenz.adapters.daemon — the warm-daemon transport.

The transport tests inject a fake dispatch, so they never import torch: they
exercise the socket protocol, the client path, idle shutdown, and per-study
isolation directly. One test drives the in-process fallback through the real
``cli.dispatch`` to prove the safety net still works.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from lenz.adapters import daemon


def _echo(argv: list[str], *, log_operations: bool | None = None) -> dict[str, Any]:
    """A stand-in dispatch: echoes the argv it received back as the result."""
    return {"ok": True, "command": argv[0] if argv else "<none>", "result": argv}


def _start_server(
    state: str, dispatch: "daemon.Dispatch", idle: str = "5"
) -> tuple[threading.Thread, Path]:
    os.environ["LENZ_DAEMON_IDLE"] = idle
    t = threading.Thread(
        target=daemon.serve, args=(state,), kwargs={"dispatch": dispatch}, daemon=True
    )
    t.start()
    sock = daemon.socket_path(state)
    for _ in range(250):  # wait up to ~5s for the socket to accept connections
        c = daemon._connect(sock)
        if c is not None:
            c.close()
            break
        time.sleep(0.02)
    return t, sock


class HelperTest(unittest.TestCase):
    def test_socket_path_is_deterministic_and_cwd_independent(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rel = os.path.relpath(str(Path(d) / "state.json"))
            self.assertEqual(
                daemon.socket_path(str(Path(d) / "state.json")),
                daemon.socket_path(os.path.abspath(rel)),
            )

    def test_socket_path_distinct_per_state(self) -> None:
        self.assertNotEqual(
            daemon.socket_path("/a/s.json"), daemon.socket_path("/b/s.json")
        )

    def test_state_arg_both_forms(self) -> None:
        self.assertEqual(
            daemon.state_arg(["suggest", "--state", "s.json"])[0], "s.json"
        )
        self.assertEqual(daemon.state_arg(["suggest", "--state=s.json"])[0], "s.json")
        self.assertEqual(daemon.state_arg(["status"])[0], None)

    def test_absolutize_state_rewrites_in_place(self) -> None:
        argv, state = daemon.absolutize_state(
            ["suggest", "--state", "s.json", "--q", "2"]
        )
        self.assertEqual(state, os.path.abspath("s.json"))
        self.assertIn(os.path.abspath("s.json"), argv)
        self.assertEqual(argv[-2:], ["--q", "2"])  # other args untouched

    def test_absolutize_state_equals_form(self) -> None:
        argv, state = daemon.absolutize_state(["suggest", "--state=s.json"])
        self.assertEqual(state, os.path.abspath("s.json"))
        self.assertEqual(argv, ["suggest", f"--state={os.path.abspath('s.json')}"])


@unittest.skipUnless(os.name == "posix", "requires POSIX daemon support")
class TransportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(lambda: os.environ.pop("LENZ_DAEMON_IDLE", None))

    def test_request_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _t, sock = _start_server(state, _echo)
            self.assertTrue(sock.exists())
            resp = daemon._request(sock, ["status", "--state", state], state)
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["command"], "status")
            self.assertEqual(resp["result"], ["status", "--state", state])

    def test_run_client_warm_path_prints_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _start_server(state, _echo)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = daemon.run_client(["status", "--state", state])
            self.assertEqual(rc, 0)
            printed = json.loads(buf.getvalue())
            self.assertTrue(printed["ok"])
            # the client absolutized --state before forwarding
            self.assertIn(os.path.abspath(state), printed["result"])

    def test_run_client_warm_path_returns_nonzero_for_error_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _start_server(
                state,
                lambda argv, *, log_operations=None: {
                    "ok": False,
                    "command": argv[0],
                    "error": "invalid request",
                    "error_code": "invalid_value",
                },
            )
            buf = io.StringIO()

            with contextlib.redirect_stdout(buf):
                rc = daemon.run_client(["status", "--state", state])

            self.assertEqual(rc, 1)
            envelope = json.loads(buf.getvalue())
            self.assertFalse(envelope["ok"])
            self.assertEqual(envelope["error_code"], "invalid_value")

    def test_two_studies_are_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sa, sb = str(Path(d) / "a.json"), str(Path(d) / "b.json")
            _start_server(
                sa,
                lambda argv, *, log_operations=None: {
                    "ok": True,
                    "command": "a",
                    "result": "A",
                },
            )
            _start_server(
                sb,
                lambda argv, *, log_operations=None: {
                    "ok": True,
                    "command": "b",
                    "result": "B",
                },
            )
            self.assertNotEqual(daemon.socket_path(sa), daemon.socket_path(sb))
            self.assertEqual(
                daemon._request(daemon.socket_path(sa), ["x"], sa)["result"], "A"
            )
            self.assertEqual(
                daemon._request(daemon.socket_path(sb), ["x"], sb)["result"], "B"
            )

    def test_bad_request_does_not_kill_server(self) -> None:
        def boom(
            argv: list[str], *, log_operations: bool | None = None
        ) -> dict[str, Any]:
            raise RuntimeError("kaboom")

        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _start_server(state, boom)
            resp = daemon._request(daemon.socket_path(state), ["suggest"], state)
            self.assertFalse(resp["ok"])
            self.assertIn("kaboom", resp["error"])
            # server still up: a second request also gets a clean error envelope
            resp2 = daemon._request(daemon.socket_path(state), ["suggest"], state)
            self.assertFalse(resp2["ok"])

    def test_client_logging_setting_is_forwarded_per_request(self) -> None:
        def report_logging(
            argv: list[str], *, log_operations: bool | None = None
        ) -> dict[str, Any]:
            return {"ok": True, "command": argv[0], "result": log_operations}

        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _start_server(state, report_logging)
            os.environ["LENZ_OPLOG"] = "0"
            self.addCleanup(lambda: os.environ.pop("LENZ_OPLOG", None))

            disabled = io.StringIO()
            with contextlib.redirect_stdout(disabled):
                daemon.run_client(["status", "--state", state])

            os.environ.pop("LENZ_OPLOG")
            enabled = io.StringIO()
            with contextlib.redirect_stdout(enabled):
                daemon.run_client(["status", "--state", state])

            self.assertFalse(json.loads(disabled.getvalue())["result"])
            self.assertTrue(json.loads(enabled.getvalue())["result"])

    def test_idle_timeout_shuts_down_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            t, sock = _start_server(state, _echo, idle="0.3")
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
            self.assertFalse(sock.exists())


@unittest.skipUnless(os.name == "posix", "requires POSIX daemon support")
class TransportMarkerTest(unittest.TestCase):
    """The server tags the op-log transport as ``daemon`` at startup; every other
    entry path keeps the in-process default."""

    def setUp(self) -> None:
        self.addCleanup(lambda: os.environ.pop("LENZ_DAEMON_IDLE", None))
        from lenz.adapters import oplog

        self.addCleanup(lambda: oplog.set_transport("in_process"))

    def test_serve_marks_transport_daemon(self) -> None:
        from lenz.adapters import oplog

        oplog.set_transport("in_process")
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            _start_server(state, _echo, idle="0.3")
            self.assertEqual(oplog._transport, "daemon")


class FallbackTest(unittest.TestCase):
    def test_no_daemon_env_runs_in_process(self) -> None:
        os.environ["LENZ_NO_DAEMON"] = "1"
        self.addCleanup(lambda: os.environ.pop("LENZ_NO_DAEMON", None))
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = daemon.run_client(
                    [
                        "create",
                        "--state",
                        state,
                        "--space",
                        json.dumps({"x": {"kind": "range", "lower": 0, "upper": 1}}),
                        "--objectives",
                        json.dumps({"loss": "minimize"}),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])
            self.assertTrue(Path(state).exists())
            # the fallback path talks to no daemon, so no socket is created
            self.assertFalse(daemon.socket_path(state).exists())

    @mock.patch.object(daemon, "_daemon_supported", return_value=False)
    def test_unsupported_platform_runs_in_process(
        self, _daemon_supported: mock.Mock
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            state = str(Path(d) / "state.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = daemon.run_client(
                    [
                        "create",
                        "--state",
                        state,
                        "--space",
                        json.dumps({"x": {"kind": "range", "lower": 0, "upper": 1}}),
                        "--objectives",
                        json.dumps({"loss": "minimize"}),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])
            self.assertTrue(Path(state).exists())
