# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema

"""Minimize the Branin function with the public Lenz Python interface."""

from __future__ import annotations

import math

import lenz

BUDGET = 12


def evaluate(config: lenz.Config) -> lenz.Metrics:
    """Evaluate one configuration outside the optimization backend."""
    x1 = float(config["x1"])
    x2 = float(config["x2"])
    b = 5.1 / (4.0 * math.pi**2)
    c = 5.0 / math.pi
    t = 1.0 / (8.0 * math.pi)
    value = (x2 - b * x1**2 + c * x1 - 6.0) ** 2
    value += 10.0 * (1.0 - t) * math.cos(x1) + 10.0
    return {"value": value}


def main() -> None:
    """Run a short sequential optimization and print the incumbent."""
    frame = lenz.Frame(
        lenz.Space(
            {
                "x1": lenz.Range(-5.0, 10.0),
                "x2": lenz.Range(0.0, 15.0),
            }
        ),
        lenz.Shelf(objectives=[lenz.Objective("value", minimize=True)]),
    )

    for _ in range(BUDGET):
        config = frame.suggest()[0].config
        frame.submit(config)
        frame.observe(config, evaluate(config))

    incumbent = frame.incumbent()
    print(incumbent.config, incumbent.metrics)


if __name__ == "__main__":
    main()
