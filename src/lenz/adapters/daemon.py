# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Warm-daemon transport for the lenz CLI.

Process-per-call pays the torch/botorch import cost on every invocation; the BO
math itself can be much faster. This module keeps one
warm server per state file: a thin, torch-free client forwards the raw argv to it
over a Unix socket and prints the JSON envelope it gets back. The server imports
the ML stack once and then answers in milliseconds.

One server per state file, keyed by the state's absolute path, so parallel
studies never share a process or block each other. The server here is
*stateless* beyond the warm imports — it just runs the same ``cli.dispatch`` the
plain CLI would, so the state file stays the sole source of truth and there is no
cache to invalidate. (Keeping the fitted Frame warm in memory is a later,
drop-in upgrade behind this same socket.)

The client always has a safety net: any transport failure falls back to running
the command in-process, so behaviour is never worse than the plain CLI. Set
``LENZ_NO_DAEMON=1`` to force the in-process path.

Operation logging is resolved by the client for every request and forwarded to
the server, so changing ``LENZ_OPLOG`` also takes effect with an existing daemon.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised by Windows CI
    fcntl = None


class Dispatch(Protocol):
    def __call__(
        self, argv: list[str], *, log_operations: bool | None = None
    ) -> dict[str, Any]:
        raise NotImplementedError


# --- socket + argv helpers (pure, torch-free) --------------------------------


def _runtime_dir() -> Path:
    """Per-user directory holding the study sockets. Kept short so the Unix
    socket path stays under the ~108-char limit."""
    user = (
        str(os.getuid())
        if hasattr(os, "getuid")
        else os.environ.get("USERNAME", "user")
    )
    d = Path(tempfile.gettempdir()) / f"lenz-{user}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def socket_path(state: str) -> Path:
    """The socket for a study, derived from its state file's absolute path. Same
    state file → same socket → same warm server; different files never collide."""
    key = hashlib.sha1(os.path.abspath(state).encode()).hexdigest()[:16]
    return _runtime_dir() / f"{key}.sock"


def state_arg(argv: list[str]) -> tuple[str | None, int]:
    """Return the ``--state`` value and the index of the token holding it
    (supporting both ``--state x`` and ``--state=x``), or ``(None, -1)``."""
    for i, a in enumerate(argv):
        if a == "--state" and i + 1 < len(argv):
            return argv[i + 1], i + 1
        if a.startswith("--state="):
            return a[len("--state=") :], i
    return None, -1


def absolutize_state(argv: list[str]) -> tuple[list[str], str | None]:
    """Rewrite ``--state`` to an absolute path so the (long-lived) server never
    depends on the client's cwd. Returns the new argv and the absolute state."""
    val, idx = state_arg(argv)
    if val is None:
        return argv, None
    ap = os.path.abspath(val)
    new = list(argv)
    new[idx] = f"--state={ap}" if new[idx].startswith("--state=") else ap
    return new, ap


# --- message framing (4-byte big-endian length prefix + JSON) ----------------


def _send_msg(conn: socket.socket, obj: dict[str, Any]) -> None:
    data = json.dumps(obj).encode()
    conn.sendall(struct.pack(">I", len(data)) + data)


def _recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(conn: socket.socket) -> dict[str, Any] | None:
    hdr = _recv_exact(conn, 4)
    if hdr is None:
        return None
    (n,) = struct.unpack(">I", hdr)
    body = _recv_exact(conn, n)
    if body is None:
        return None
    return json.loads(body.decode())


# --- client ------------------------------------------------------------------


class _DaemonUnavailable(Exception):
    """Raised inside the client when the warm path can't be used; the caller
    then falls back to in-process dispatch."""


def _idle_timeout() -> float:
    return float(os.environ.get("LENZ_DAEMON_IDLE", "300"))


def _startup_timeout() -> float:
    return float(os.environ.get("LENZ_DAEMON_STARTUP", "60"))


def _daemon_supported() -> bool:
    return fcntl is not None and hasattr(socket, "AF_UNIX")


def _connect(sock: Path) -> socket.socket | None:
    if not sock.exists():
        return None
    try:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.connect(str(sock))
        return c
    except OSError:
        # stale socket (server crashed) or refused — treat as "no server"
        return None


def _spawn_server(state: str) -> None:
    """Re-exec this same binary in server mode, detached, for one study."""
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lenz",
            "__serve",
            "--state",
            state,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _await_server(sock: Path) -> socket.socket | None:
    deadline = time.monotonic() + _startup_timeout()
    while time.monotonic() < deadline:
        c = _connect(sock)
        if c is not None:
            return c
        time.sleep(0.1)
    return None


def _request(
    sock: Path, argv: list[str], state: str, *, log_operations: bool = True
) -> dict[str, Any]:
    conn = _connect(sock)
    if conn is None:
        _spawn_server(state)
        conn = _await_server(sock)
    if conn is None:
        raise _DaemonUnavailable()
    try:
        _send_msg(conn, {"argv": argv, "log_operations": log_operations})
        resp = _recv_msg(conn)
    finally:
        conn.close()
    if resp is None:
        raise _DaemonUnavailable()
    return resp


def _run_in_process(argv: list[str], *, log_operations: bool) -> int:
    """Fallback: import the ML stack and run the command in this process, exactly
    as the plain CLI would."""
    from lenz.adapters.cli import dispatch

    envelope = dispatch(argv, log_operations=log_operations)
    print(json.dumps(envelope))
    return 0 if envelope["ok"] else 1


def run_client(argv: list[str]) -> int:
    """Forward one command to its warm daemon and print the envelope; fall back
    to in-process dispatch on any transport failure. Returns the exit code."""
    from lenz.adapters import oplog

    log_operations = oplog.enabled()
    if os.environ.get("LENZ_NO_DAEMON") or not _daemon_supported():
        return _run_in_process(argv, log_operations=log_operations)
    new_argv, state = absolutize_state(argv)
    if state is None:
        # no --state (bad args / help): let the in-process path report it
        return _run_in_process(argv, log_operations=log_operations)
    try:
        envelope = _request(
            socket_path(state),
            new_argv,
            state,
            log_operations=log_operations,
        )
    except _DaemonUnavailable:
        return _run_in_process(argv, log_operations=log_operations)
    print(json.dumps(envelope))
    return 0 if envelope["ok"] else 1


# --- server ------------------------------------------------------------------


def _acquire_lock(sock: Path) -> "int | None":
    """Exclusive, non-blocking flock guarding one study's socket. Returns the
    open fd, or None if another server already owns it. The lock releases
    automatically when this process dies — no stale lock to clean up."""
    if fcntl is None:
        return None
    lockf = sock.with_suffix(".lock")
    fd = os.open(str(lockf), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _handle(conn: socket.socket, dispatch: Dispatch) -> None:
    req = _recv_msg(conn)
    if req is None:
        return
    argv = req.get("argv", [])
    log_operations = bool(req.get("log_operations", True))
    try:
        envelope = dispatch(argv, log_operations=log_operations)
    except Exception as e:
        # A single bad request must not take down the warm process that every
        # subsequent call depends on — turn it into an error envelope instead.
        cmd = argv[0] if argv else "<none>"
        envelope = {
            "ok": False,
            "command": cmd,
            "error": f"{type(e).__name__}: {e}",
            "error_code": "internal_error",
        }
    _send_msg(conn, envelope)


def _serve_loop(sock: Path, dispatch: Dispatch) -> None:
    if sock.exists():
        sock.unlink()  # clear a stale socket; we hold the lock, so we're alone
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock))
        srv.listen(16)
        srv.settimeout(_idle_timeout())
        while True:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                return  # idle long enough — shut down and free the memory
            with conn:
                _handle(conn, dispatch)
    finally:
        srv.close()


def serve(state: str, dispatch: Dispatch | None = None) -> int:
    """Run the warm server for one state file until it goes idle. Imports the ML
    stack once (via ``cli.dispatch``) unless a dispatch is injected (tests)."""
    from lenz.adapters import oplog

    oplog.set_transport("daemon")
    if dispatch is None:
        from lenz.adapters.cli import dispatch as real_dispatch

        dispatch = real_dispatch
    sock = socket_path(state)
    lock = _acquire_lock(sock)
    if lock is None:
        return 0  # another server owns this study; the client will reach it
    try:
        _serve_loop(sock, dispatch)
    finally:
        if sock.exists():
            sock.unlink()
        os.close(lock)
    return 0
