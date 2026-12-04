# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regenerate the runtime-only JAHS initial datasets used by the surrogate arm.

The archived cost-aware cohorts gave SARA ``runtime_history.json``: the first
128 points of a scrambled Sobol sequence (scipy, 13 dimensions, seed 0) mapped
onto the numeric search space, each labelled with the JAHS surrogate's
epoch-200 ``runtime`` prediction. These files derive from the JAHS surrogate
models, so they are regenerated locally from separately downloaded assets rather
than distributed.

    lenz-bench-jahs-history --task cifar10 --out "$LENZ_JAHS_RUNTIME_HISTORY"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from lenz_bench.jahs.client import JahsClient
from lenz_bench.jahs.config import official_config

TASKS: tuple[str, ...] = ("cifar10", "fashion_mnist", "colorectal_histology")
NUM_OBSERVATIONS = 128
_CHOICES: dict[str, tuple[float, ...]] = {
    "N": (1, 3, 5),
    "W": (4, 8, 16),
    **{f"Op{index}": (0, 1, 2, 3, 4) for index in range(1, 7)},
    "Resolution": (0.25, 0.5, 1.0),
    "TrivialAugment": (0, 1),
    "Activation": (0, 1, 2),
}
_LOG_RANGES: dict[str, tuple[float, float]] = {
    "LearningRate": (1e-3, 1.0),
    "WeightDecay": (1e-5, 1e-2),
}
# Sobol column order: the order the task text lists the search space.
COLUMNS: tuple[str, ...] = (*_CHOICES, *_LOG_RANGES)


def sobol_configs(count: int = NUM_OBSERVATIONS) -> list[dict[str, float]]:
    """The first ``count`` scrambled-Sobol (seed 0) configurations."""
    from scipy.stats import qmc

    points = qmc.Sobol(d=len(COLUMNS), scramble=True, seed=0).random(count)
    configs = []
    for row in points:
        config: dict[str, float] = {}
        for name, u in zip(COLUMNS, row):
            if name in _CHOICES:
                choices = _CHOICES[name]
                config[name] = choices[min(int(u * len(choices)), len(choices) - 1)]
            else:
                low, high = _LOG_RANGES[name]
                config[name] = 10 ** (math.log10(low) + u * math.log10(high / low))
        configs.append(config)
    return configs


def build_history(task: str, client: JahsClient | None = None) -> dict[str, object]:
    """Label the Sobol prefix with epoch-200 surrogate runtimes for ``task``."""
    client = client or JahsClient(task=task, metrics=("runtime",))
    try:
        observations = [
            {
                "config": config,
                "source": f"sobol_index:{index}",
                "value": client.evaluate(official_config(config), epoch=200)["runtime"],
            }
            for index, config in enumerate(sobol_configs())
        ]
    finally:
        client.close()
    return {
        "metric": "training_time_seconds",
        "observations": observations,
        "source": f"historical-runtime-sobol-seed0-prefix{NUM_OBSERVATIONS}",
        "version": 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.task:
        path = args.out / f"runtime_history_{task}_{NUM_OBSERVATIONS}.json"
        history = build_history(task)
        path.write_text(json.dumps(history, indent=2, sort_keys=True) + "\n")
        print(path)


if __name__ == "__main__":
    main()
