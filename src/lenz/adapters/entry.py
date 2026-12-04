# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""CLI entry point — a torch-free dispatcher between client and server modes.

Kept deliberately import-light: importing this module must NOT pull in torch /
botorch, so the common client path pays only Python startup, not the ~7s ML
import. The heavy machinery
(``lenz.adapters.cli.dispatch``) is imported lazily and only in
the process that actually needs it — the warm server or the in-process fallback.

The installed ``lenz`` console script points here. Stateful commands and
explicit ``--json`` metadata use JSON envelopes; help is human-readable by
default. The hidden ``__serve`` subcommand is how the client re-execs this binary
as a daemon; it is not part of the user-facing surface.
"""

from __future__ import annotations

import json
import os
import sys

from lenz.cli_help import handle_help_request
from lenz.contract import __version__


def main(argv: list[str] | None = None) -> int:
    """Dispatch to server mode (``lenz __serve --state s.json``) or, for every
    real command, the warm-daemon client. Returns the process exit code."""
    args = argv if argv is not None else sys.argv[1:]
    no_surrogate = bool(os.environ.get("LENZ_NOSURROGATE"))
    if args == ["--version"]:
        _print_metadata("version", {"version": __version__})
        return 0
    help_result = handle_help_request(args, no_surrogate=no_surrogate)
    if help_result is not None:
        return help_result
    if args and args[0] == "__serve":
        from lenz.adapters.daemon import serve

        state = _serve_state(args[1:])
        if state is None:
            return 1
        return serve(state)
    from lenz.adapters.daemon import run_client

    return run_client(args)


def _print_metadata(command: str, result: object) -> None:
    sys.stdout.write(
        json.dumps({"ok": True, "command": command, "result": result}) + "\n"
    )


def _serve_state(args: list[str]) -> str | None:
    for i, a in enumerate(args):
        if a == "--state" and i + 1 < len(args):
            return args[i + 1]
    return None
