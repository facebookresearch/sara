# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema

"""Launch Sara with the prompt resources packaged by Lenz."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

_PI_QUICKSTART = "https://pi.dev/docs/quickstart"
_THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lenz-sara",
        description="Launch Pi with Lenz's packaged Sara prompts.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("PI_MODEL"),
        help="Pi model pattern or provider/model ID; otherwise use Pi's default.",
    )
    parser.add_argument(
        "--thinking",
        choices=_THINKING_LEVELS,
        default=os.environ.get("PI_THINKING", "high"),
        help="Pi thinking level (default: PI_THINKING or high).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Start Pi with Sara's system prompt and Lenz reference."""
    args, pi_args = _parser().parse_known_args(argv)
    pi = shutil.which("pi")
    if pi is None:
        sys.stderr.write(
            f"Pi is not installed. Follow the Quickstart at {_PI_QUICKSTART}\n"
        )
        return 127

    resources = files("lenz.sara")
    command = [pi]
    if args.model:
        command.extend(["--model", args.model])
    command.extend(
        [
            "--thinking",
            args.thinking,
            "--tools",
            "read,bash",
            "--system-prompt",
            resources.joinpath("SYSTEM.md").read_text(encoding="utf-8"),
            "--append-system-prompt",
            resources.joinpath("LENZ_REFERENCE.md").read_text(encoding="utf-8"),
        ]
    )
    if pi_args[:1] == ["--"]:
        pi_args = pi_args[1:]
    command.extend(pi_args)
    child_env = dict(os.environ)
    child_env["PATH"] = os.pathsep.join(
        [str(Path(sys.executable).parent), child_env.get("PATH", "")]
    )
    return subprocess.call(command, env=child_env)


if __name__ == "__main__":
    raise SystemExit(main())
