# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""The black-box oracle for the SARA arm.

SARA optimizes a function she cannot identify. Her sandbox holds only a ``.token``
(an opaque id) and an ``evaluate`` symlink to this binary; the token metadata (the
problem key + encoding + budget) and the optimum live OUTSIDE the sandbox
(``$LENZ_BENCH_ROOT/sara/_tokens``). During a SARA run, each short-lived command
forwards to a private server that retains the problem and enforces the budget. The
token lookup remains as a compatible one-shot fallback.

All problem-specific logic lives in the ``Problem`` (``evaluate``); the oracle is
a thin, uniform shim -- no per-problem branching, no benchmark-identity leak.

    evaluate '{"x0": 0.3, "x1": 0.7}'      # the sandbox shim -> oracle eval
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import cast

from lenz_bench.oracle_budget import reserve
from lenz_bench.oracle_ledger import append_evaluation
from lenz_bench.oracle_protocol import request, SOCKET_MARKER
from lenz_bench.paths import bench_root


def tokens_dir() -> Path:
    path = bench_root() / "sara" / "_tokens"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _evaluate(token: str, config: dict[str, float]) -> dict[str, object]:
    from lenz_bench.encoding import Encoding
    from lenz_bench.registry import get_problem

    meta = json.loads((tokens_dir() / f"{token}.json").read_text())
    budget = int(meta["budget"])

    evaluation_id = reserve(tokens_dir() / f"{token}.count", budget)
    if evaluation_id is None:
        return {"error": "budget exhausted"}

    problem = get_problem(meta["problem"])
    encoding = Encoding(meta["encoding"])
    # ``seed`` matters only for seeded problems (per-seed shifted synthetics); it is
    # absent for older tokens, in which case the problem's default is used.
    seed = meta.get("seed")
    # Observation-noise fraction pinned in the token (env-independent at eval time);
    # the oracle serves the NOISY value, while the harvest re-evaluates noiseless for
    # scoring.
    noise_fraction = float(meta.get("noise_fraction", 0.0) or 0.0)
    evaluation_log = Path(
        meta.get("evaluation_log") or tokens_dir() / f"{token}.evaluations.jsonl"
    )
    try:
        result = dict(
            problem.evaluate(
                config,
                encoding,
                seed=seed,
                noise_fraction=noise_fraction,
            )
        )
    except Exception:
        append_evaluation(evaluation_log, evaluation_id, config, None)
        raise
    append_evaluation(evaluation_log, evaluation_id, config, result)
    return result


def evaluate_config(
    config: dict[str, float],
    token_argument: str | None,
    working_directory: Path,
) -> dict[str, object]:
    """Dispatch one CLI evaluation to the active server or cold fallback."""
    token_path = working_directory / ".token"
    token = token_argument or token_path.read_text().strip()
    marker = working_directory / SOCKET_MARKER
    explicit_token_matches = (
        token_argument is None
        or token_path.exists()
        and token_path.read_text().strip() == token_argument
    )
    if marker.exists() and explicit_token_matches:
        socket_path = working_directory / marker.read_text().strip()
        return request(socket_path, config)
    return _evaluate(token, config)


def main() -> None:
    # The oracle communicates only via stdout JSON. Ax's import chain otherwise
    # emits warnings that become agent context on every cold fallback invocation.
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
    finally:
        os.close(devnull)
    parser = argparse.ArgumentParser(description="black-box oracle (eval one config)")
    parser.add_argument("config", help='config JSON, e.g. {"x0":0.3,"x1":0.7}')
    parser.add_argument("--token", default=None, help="defaults to ./.token")
    args = parser.parse_args()
    config = cast(dict[str, float], json.loads(args.config))
    result = evaluate_config(config, args.token, Path.cwd())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
