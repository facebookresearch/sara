# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Generate or verify the checked-in Lenz CLI reference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lenz.cli_help import render_cli_markdown


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument(
        "--check",
        metavar="PATH",
        type=Path,
        help="Exit nonzero when PATH does not equal the generated reference.",
    )
    destinations.add_argument(
        "--output",
        metavar="PATH",
        type=Path,
        help="Write the generated reference to PATH instead of stdout.",
    )
    return parser


def _check(path: Path, rendered: str) -> int:
    try:
        current = path.read_text(encoding="utf-8")
    except OSError as error:
        sys.stderr.write(f"Unable to read {path}: {error}\n")
        return 1
    if current == rendered:
        return 0
    sys.stderr.write(f"Generated CLI reference differs from {path}.\n")
    return 1


def _write(path: Path, rendered: str) -> int:
    try:
        path.write_text(rendered, encoding="utf-8")
    except OSError as error:
        sys.stderr.write(f"Unable to write {path}: {error}\n")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """Print, write, or verify the generated CLI reference."""

    args = _parser().parse_args(argv)
    rendered = render_cli_markdown()
    if args.check is not None:
        return _check(args.check, rendered)
    if args.output is not None:
        return _write(args.output, rendered)
    sys.stdout.write(rendered)
    return 0
