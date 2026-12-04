#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema

"""Stand-in 'training run' for the lenz MOBO demo — a fake LLM trainer.

This is the thing lenz does NOT do: it computes the objective. It pretends to
train a small transformer and reports two outcomes, **logloss** and **flops**, as
a function of the hyper/architecture config. No model is trained; the numbers come
from an approximate Chinchilla-style scaling law plus a training-quality penalty.
It is a *black box* to the agent: config in, metrics out.

    python -m lenz.sara.experiments.train_run \
      '{"lr": 0.01, "embedding_dim": 256, "n_layers": 8, "n_data": 2e9}'
    → {"logloss": 4.69, "flops": 75.5}

Config keys (the agent builds the search space from these):
- lr            float, log-scale, ~[1e-4, 1e-1]   — learning rate
- embedding_dim int,   e.g. [64, 1024] step 64    — model width (d_model)
- n_layers      int,   e.g. [2, 32]               — model depth
- dropout       float, [0, 0.5]  (optional, default 0.1) — regularization
- n_data        float, log-scale, [1e8, 1e10]     — training tokens D

Outcomes:
- logloss  validation cross-entropy (lower is better)
- flops    total training FLOPs in PFLOP = 1e15 (lower is cheaper)

The story (so the two objectives genuinely trade off):
- Bigger model (more params N = 12·layers·d_model²) and more data (D tokens) →
  lower loss FLOOR via the Chinchilla term E + A/N^α + B/D^β, but FLOPs ∝ N·D, so
  compute rises. That tension is the Pareto front: minimize logloss AND flops.
- N and D genuinely trade off *against each other* under a compute budget: for a
  fixed FLOPs you must split spend between a bigger model and more tokens
  (Chinchilla-style allocation), not just crank one.
- For any model you must still *train it well*: there is an optimal lr that drifts
  smaller as the model grows (a log-quadratic penalty around it), and a mild
  dropout optimum. Bad lr can cost more loss than a whole size step — so the agent
  has to tune lr/dropout while navigating the size↔data↔compute trade-off.

Pure stdlib (no torch / numpy / lenz). A tiny, deterministic per-config noise term
makes it look like a real measurement while staying reproducible (re-evaluating
the same config returns the same value).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys

# --- scaling-law constants (Chinchilla-flavored, retuned for a toy param range) -
# Scaling-law constants for this packaged synthetic experiment.
E = 1.69  # irreducible loss
A = 406.0  # parameter (N) scaling coefficient
ALPHA = 0.34  # Chinchilla N (parameter) exponent
B = 410.0  # data (D) scaling coefficient
BETA = 0.28  # Chinchilla D (data) exponent

# --- training-quality penalties ------------------------------------------------
C_LR = 0.6  # lr-mismatch weight (per decade², in loss units)
LR_REF = 0.01  # optimal lr at the reference model size
N_REF = 1.0e7  # reference param count for the lr optimum
LR_SHIFT = 0.12  # how fast the optimal lr shrinks with model size
C_DROPOUT = 1.2  # dropout-mismatch weight
DROPOUT_OPT = 0.1  # optimal dropout

NOISE_STD = 0.01  # per-config measurement noise on logloss (reproducible)


def _params(embedding_dim: float, n_layers: float) -> float:
    """Approximate transformer parameter count: 12·layers·d_model²."""
    return 12.0 * n_layers * embedding_dim**2


def _lr_opt(n_params: float) -> float:
    """The loss-minimizing lr for a model of this size — drifts smaller as the
    model grows, so lr and size interact."""
    return LR_REF * (N_REF / n_params) ** LR_SHIFT


def _noise(cfg: dict[str, float]) -> float:
    """Small noise, deterministic in the config (same config → same value)."""
    key = json.dumps(cfg, sort_keys=True)
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    return random.Random(seed).gauss(0.0, NOISE_STD)


def train_run(cfg: dict[str, float]) -> dict[str, float]:
    """Map a config to {logloss, flops}. See the module docstring for the model."""
    lr = float(cfg["lr"])
    embedding_dim = float(cfg["embedding_dim"])
    n_layers = float(cfg["n_layers"])
    dropout = float(cfg.get("dropout", DROPOUT_OPT))
    n_data = float(cfg["n_data"])
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if n_data <= 0:
        raise ValueError(f"n_data must be positive, got {n_data}")

    n_params = _params(embedding_dim, n_layers)
    # Chinchilla scaling floor: bigger model (N) AND more data (D) both lower it.
    loss_floor = E + A / n_params**ALPHA + B / n_data**BETA
    lr_penalty = C_LR * (math.log10(lr) - math.log10(_lr_opt(n_params))) ** 2
    dropout_penalty = C_DROPOUT * (dropout - DROPOUT_OPT) ** 2
    logloss = loss_floor + lr_penalty + dropout_penalty + _noise(cfg)

    flops_pflop = 6.0 * n_params * n_data / 1e15  # total training FLOPs, in PFLOP
    return {"logloss": logloss, "flops": flops_pflop}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.stderr.write("usage: train_run.py '<config json>'\n")
        return 2
    print(json.dumps(train_run(json.loads(argv[0]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
