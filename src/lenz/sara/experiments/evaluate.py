#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema

"""Stand-in experiment for the lenz CLI agent demo.

This is the thing lenz does NOT do: it computes the objective. It stands in for
ONE black-box experiment — internally the Branin-Hoo function, but it never says
so. In a real setup this script would submit a training run, query a service, or
kick off a physical experiment and block for the result; the agent would call its
own job runner, not this file. It takes a config and returns metrics — nothing
else, no benchmark selector.

The metric is reported under the **neutral name "y"** on purpose: an agent that
saw the objective called "branin" could just recall the known optimum instead of
optimizing. The experiment is opaque; the agent must actually search.

Pure stdlib (no torch / no lenz import) — run it like any external job:

    python3 evaluate.py '{"x1": -3.14, "x2": 12.27}'

It prints one JSON line of metrics — exactly what `lenz observe --metrics '<...>'`
expects after the config has been submitted, keyed by the objective name the demo
creates the frame with ("y"):

    {"y": 0.4012}

The config keys (x1 in [-5,10], x2 in [0,15]) match the inline space the demo
scripts define; the objective's true global minimum is ~0.397887.
"""

from __future__ import annotations

import json
import math
import sys


def branin(cfg: dict[str, float]) -> float:
    """Standard Branin-Hoo (matches BoTorch's Branin; global min ~0.397887)."""
    x1, x2 = float(cfg["x1"]), float(cfg["x2"])
    a = 1.0
    b = 5.1 / (4.0 * math.pi**2)
    c = 5.0 / math.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * math.pi)
    return a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1.0 - t) * math.cos(x1) + s


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.stderr.write("usage: evaluate.py '<config json>'\n")
        return 2
    config = json.loads(argv[0])
    print(json.dumps({"y": branin(config)}))  # neutral name — see module docstring
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
