# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Mixed search-space encoding — the lenz keystone.

Two distinct encodings (design R1, no one-hot):

- **Model encoding** maps each parameter to exactly one column of the GP input.
  It applies a *unit transform only*: log10 for log-scale ranges, level index
  for choices, identity otherwise. Normalization to the unit cube is NOT done
  here — it is BoTorch's ``Normalize`` transform, fed ``model_bounds`` recomputed
  from the *current* bounds every fit (the mutability rule).
- **Optimizer encoding** enumerates the discrete columns (``discrete_levels``);
  ``core.optimize`` turns those into ``fixed_features_list`` / discrete-dim maps.

Columns split into ``cont_dims`` (continuous, integer, ordered-choice — all
normalized as continuous, rounded on decode where needed) and ``cat_dims``
(unordered choice — an ordinal level code fed to ``MixedSingleTaskGP``'s
``CategoricalKernel``, never normalized).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from lenz.types import Choice, Config, Range
from torch import Tensor

_Param = Range | Choice


@dataclass(frozen=True)
class _Column:
    """Per-parameter model-encoding metadata, one column of the GP input."""

    name: str
    is_categorical: bool  # unordered choice → CategoricalKernel dim
    log_scale: bool
    lower: float  # model-unit lower bound (log10'd if log_scale)
    upper: float  # model-unit upper bound
    # discrete grid in model units; None for free continuous dims
    levels: list[float] | None
    # original values for choices, by level index; None for ranges
    choice_values: list[object] | None
    return_int: bool  # decode should yield a Python int (integer Range)


class Space:
    """A mixed search space: a named dict of ``Range``/``Choice`` parameters.

    Owns the model encoding (one column per parameter) and the optimizer encoding
    (enumerated discrete levels). See the module docstring for the two-encoding
    split.
    """

    def __init__(self, params: dict[str, _Param]) -> None:
        """Initialize a search space from named parameter definitions.

        Args:
            params: Parameter definitions in model-column order.
        """
        self._params: dict[str, _Param] = dict(params)
        self._columns: list[_Column] = [
            _build_column(name, spec) for name, spec in params.items()
        ]
        self._index: dict[str, int] = {
            col.name: i for i, col in enumerate(self._columns)
        }

    @property
    def names(self) -> list[str]:
        """Parameter names in column order (insertion order)."""
        return [col.name for col in self._columns]

    @property
    def dim(self) -> int:
        """Number of model-encoding columns (== number of parameters)."""
        return len(self._columns)

    @property
    def cont_dims(self) -> list[int]:
        """Column indices normalized as continuous (continuous / int / ordered)."""
        return [i for i, col in enumerate(self._columns) if not col.is_categorical]

    @property
    def cat_dims(self) -> list[int]:
        """Column indices that are unordered categoricals (CategoricalKernel)."""
        return [i for i, col in enumerate(self._columns) if col.is_categorical]

    @property
    def has_categoricals(self) -> bool:
        """Whether any parameter is an unordered choice (→ MixedSingleTaskGP)."""
        return any(col.is_categorical for col in self._columns)

    def encode(self, config: Config) -> Tensor:
        """Encode one config dict (original units) into a model-input row."""
        row = [_encode_value(col, config[col.name]) for col in self._columns]
        return torch.tensor(row, dtype=torch.double)

    def encode_batch(self, configs: list[Config]) -> Tensor:
        """Encode a list of configs into an (n, dim) model-input tensor."""
        if not configs:
            return torch.empty((0, self.dim), dtype=torch.double)
        return torch.stack([self.encode(c) for c in configs])

    def decode(self, row: Tensor) -> Config:
        """Decode a model-input row back to a config dict (inverts ``encode``;
        rounds integers/choices, inverts log)."""
        values = row.tolist()
        return {
            col.name: _decode_value(col, values[i])
            for i, col in enumerate(self._columns)
        }

    def model_bounds(self, overrides: dict[str, list[float]] | None = None) -> Tensor:
        """The (2, dim) box in model-encoded units, with optional per-name
        overrides (original units; log-mapped for log params)."""
        lower = [col.lower for col in self._columns]
        upper = [col.upper for col in self._columns]
        for name, (lo, hi) in (overrides or {}).items():
            i = self._index[name]
            col = self._columns[i]
            lower[i] = math.log10(lo) if col.log_scale else float(lo)
            upper[i] = math.log10(hi) if col.log_scale else float(hi)
        return torch.tensor([lower, upper], dtype=torch.double)

    def discrete_levels(
        self, overrides: dict[str, list[float]] | None = None
    ) -> dict[int, list[float]]:
        """Column index → enumerated model-unit levels, for each discrete dim
        (int / stepped float / choice). Drives the optimizer dispatch.

        With ``overrides`` (original-unit ``{name: [lo, hi]}`` search-box bounds),
        each overridden discrete dim's grid is filtered to the levels inside the
        box — so a narrowed box doesn't leave the optimizer a grid that runs past
        it. Raises if an override leaves a discrete dim with no grid point.
        """
        overrides = overrides or {}
        result: dict[int, list[float]] = {}
        for i, col in enumerate(self._columns):
            if col.levels is None:
                continue
            levels = col.levels
            if col.name in overrides and not col.is_categorical:
                lo, hi = float(overrides[col.name][0]), float(overrides[col.name][1])
                if col.log_scale:  # levels are in log units; match the override
                    lo, hi = math.log10(lo), math.log10(hi)
                kept = [v for v in levels if lo - 1e-9 <= v <= hi + 1e-9]
                if not kept:
                    raise ValueError(
                        f"bounds on '{col.name}' [{lo}, {hi}] contain no grid point "
                        f"(levels are step-spaced over [{levels[0]}, {levels[-1]}]); "
                        "widen the box to include one"
                    )
                levels = kept
            result[i] = levels
        return result

    def index(self, name: str) -> int:
        """Column index of a parameter by name."""
        return self._index[name]

    def is_choice(self, name: str) -> bool:
        """Whether a parameter is a ``Choice`` (ordered or categorical)."""
        return self._columns[self._index[name]].choice_values is not None

    def encode_scalar(self, name: str, value: object) -> float:
        """Model-unit encoding of a single value (level index for a choice, log10
        for a log range, identity otherwise) — used to pin a dim at a value."""
        return _encode_value(self._columns[self._index[name]], value)

    def box_around(self, name: str, center: float, radius: float) -> list[float]:
        """Original-unit ``[lo, hi]`` of half-width ``radius`` × (domain width)
        around ``center`` for a range parameter, clipped to the domain. Log-scale
        dims use the *log* width, so the box is symmetric in log space (decades)."""
        param = self._params[name]
        if not isinstance(param, Range):
            raise ValueError(f"box_around: '{name}' is not a range parameter")
        lo0, hi0 = float(param.lower), float(param.upper)
        if param.log_scale:
            c = math.log10(float(center))
            half = radius * (math.log10(hi0) - math.log10(lo0))
            lo, hi = 10 ** (c - half), 10 ** (c + half)
        else:
            half = radius * (hi0 - lo0)
            lo, hi = float(center) - half, float(center) + half
        return [max(lo0, lo), min(hi0, hi)]

    def domain(self) -> dict[str, tuple[float, float]]:
        """Original-unit (lower, upper) for each continuous Range parameter.

        The immutable domain the GP normalizes on. The acquisition search box
        (``set_bounds``) must stay a subset of this; widening it is a domain
        change, out of scope for the automated/agent loop.
        """
        return {
            name: (float(p.lower), float(p.upper))
            for name, p in self._params.items()
            if isinstance(p, Range)
        }

    # --- serialization (raw spec; the model is never serialized) -------------

    def to_spec(self) -> dict[str, dict[str, object]]:
        """Serialize the parameter specs to plain dicts (JSON-friendly)."""
        spec: dict[str, dict[str, object]] = {}
        for name, param in self._params.items():
            if isinstance(param, Range):
                spec[name] = {
                    "kind": "range",
                    "lower": param.lower,
                    "upper": param.upper,
                    "step": param.step,
                    "type": param.type,
                    "log_scale": param.log_scale,
                }
            else:  # Choice
                spec[name] = {
                    "kind": "choice",
                    "values": param.values,
                    "ordered": param.ordered,
                }
        return spec

    @classmethod
    def from_spec(cls, spec: dict[str, dict[str, object]]) -> "Space":
        """Rebuild a Space from ``to_spec`` output."""
        params: dict[str, _Param] = {}
        for name, d in spec.items():
            kind = d.get("kind", "range")
            if kind == "range":
                param_type = d.get("type", "float")
                if param_type not in ("float", "int"):
                    raise ValueError(
                        f"range '{name}': type must be 'float' or 'int', "
                        f"got {param_type!r}"
                    )
                params[name] = Range(
                    lower=d["lower"],
                    upper=d["upper"],
                    step=d.get("step"),
                    type=cast(str, param_type),
                    log_scale=d.get("log_scale", False),
                )
            elif kind == "choice":
                params[name] = Choice(
                    values=d["values"], ordered=d.get("ordered", False)
                )
            else:
                raise ValueError(
                    f"param '{name}': kind must be 'range' or 'choice', got '{kind}'"
                )
        return cls(params)


def _build_column(name: str, spec: _Param) -> _Column:
    if isinstance(spec, Range):
        return _build_range_column(name, spec)
    if isinstance(spec, Choice):
        return _build_choice_column(name, spec)
    raise TypeError(f"Unsupported parameter spec for '{name}': {type(spec)}")


def _build_range_column(name: str, spec: Range) -> _Column:
    if spec.upper <= spec.lower:
        raise ValueError(
            f"range '{name}': upper ({spec.upper}) must exceed lower ({spec.lower})"
        )
    if spec.step is not None and spec.step <= 0:
        raise ValueError(f"range '{name}': step must be positive, got {spec.step}")
    if spec.log_scale and spec.lower <= 0:
        raise ValueError(
            f"log-scale range '{name}' needs a positive lower bound, got {spec.lower}"
        )
    is_int = spec.type == "int"
    lower = math.log10(spec.lower) if spec.log_scale else float(spec.lower)
    upper = math.log10(spec.upper) if spec.log_scale else float(spec.upper)
    step = spec.step if spec.step is not None else (1.0 if is_int else None)
    grid = _grid(spec.lower, spec.upper, step) if step is not None else None
    # Levels live in MODEL units (log10 for log-scale dims) so the optimizer's
    # discrete grid matches the column's encoded bounds; decode inverts the log.
    # (Without this, a log-int dim's grid stays in original units and the
    # optimizer proposes e.g. 200 in log space -> decode 10**200 overflows.)
    levels = (
        [math.log10(v) for v in grid] if grid is not None and spec.log_scale else grid
    )
    return _Column(
        name=name,
        is_categorical=False,
        log_scale=spec.log_scale,
        lower=lower,
        upper=upper,
        levels=levels,
        choice_values=None,
        return_int=is_int,
    )


def _build_choice_column(name: str, spec: Choice) -> _Column:
    if not spec.values:
        raise ValueError(f"choice '{name}' must have at least one value")
    n = len(spec.values)
    return _Column(
        name=name,
        is_categorical=not spec.ordered,
        log_scale=False,
        lower=0.0,
        upper=float(n - 1),
        levels=[float(i) for i in range(n)],
        choice_values=list(spec.values),
        return_int=False,
    )


def _grid(lower: float, upper: float, step: float) -> list[float]:
    """Enumerate ``lower, lower+step, … <= upper`` (inclusive of ``upper``)."""
    n = int(round((upper - lower) / step))
    return [float(lower + i * step) for i in range(n + 1)]


def _encode_value(col: _Column, value: object) -> float:
    if col.choice_values is not None:
        return float(col.choice_values.index(value))
    assert isinstance(value, (int, float))
    if col.log_scale:
        return math.log10(float(value))
    return float(value)


def _decode_value(col: _Column, value: float) -> object:
    if col.choice_values is not None:
        idx = int(round(value))
        idx = max(0, min(len(col.choice_values) - 1, idx))
        return col.choice_values[idx]
    if col.levels is not None:
        # snap to the nearest grid level (optimizer candidates are already on the
        # grid; this corrects off-grid values from Sobol warm-up / raw decode).
        # Levels are in model units, so invert the log encoding after snapping.
        snapped = min(col.levels, key=lambda level: abs(level - value))
        native = 10.0**snapped if col.log_scale else snapped
        return int(round(native)) if col.return_int else native
    if col.log_scale:
        return 10.0**value
    if col.return_int:
        rounded = int(round(value))
        lo, hi = int(round(col.lower)), int(round(col.upper))
        return max(lo, min(hi, rounded))
    return float(value)
