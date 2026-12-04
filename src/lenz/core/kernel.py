# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Compile JSON-shaped kernel configuration into fresh GPyTorch kernels."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import cast

from botorch.models.kernels.categorical import CategoricalKernel
from gpytorch.kernels import (
    AdditiveKernel,
    Kernel,
    MaternKernel,
    ProductKernel,
    RBFKernel,
    ScaleKernel,
)
from lenz.kernel_contract import (
    DEFAULT_MATERN_NU,
    KernelKind,
    KernelOperator,
    SUPPORTED_KERNEL_KINDS,
    SUPPORTED_KERNEL_OPERATORS,
    SUPPORTED_MATERN_NU,
)
from lenz.space import Space
from lenz.types import KernelExpression, KernelPolicy


@dataclass(frozen=True)
class _Leaf:
    kind: KernelKind
    dimensions: tuple[str, ...]
    indices: tuple[int, ...]
    nu: float | None = None


@dataclass(frozen=True)
class _Composite:
    op: KernelOperator
    terms: tuple[_Leaf | _Composite, ...]


_Node = _Leaf | _Composite


@dataclass(frozen=True)
class _LeafSpec:
    kind: KernelKind
    nu: float | None = None


@dataclass(frozen=True)
class ResolvedKernelPlan:
    """An immutable, validated kernel plan tied to a search-space encoding."""

    _root: _Node
    canonical_json: str
    fingerprint: str

    @property
    def expression(self) -> KernelExpression:
        """Return a fresh JSON-friendly representation of the resolved plan."""
        return _node_expression(self._root)

    def build(self) -> Kernel:
        """Build a fresh GPyTorch kernel with no shared learned parameters."""
        kernel = _build_unscaled(self._root)
        if isinstance(self._root, _Composite) and self._root.op == "add":
            return kernel
        return ScaleKernel(kernel)


def resolve_kernel(
    expression: KernelExpression,
    space: Space,
) -> ResolvedKernelPlan:
    """Validate and canonicalize an expression or grouped shorthand."""
    if not isinstance(expression, dict):
        raise ValueError("kernel expression must be a JSON object")
    if any(key in expression for key in ("composition", "default", "by_dimension")):
        root = _compile_grouped_shorthand(expression, space)
    else:
        root = _parse_expression(expression, space, path="kernel")
    canonical_expression = _node_expression(root)
    canonical_json = json.dumps(
        canonical_expression,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return ResolvedKernelPlan(
        _root=root,
        canonical_json=canonical_json,
        fingerprint=hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
    )


def resolve_kernel_policy(
    policy: KernelPolicy | None,
    space: Space,
    outcome: str,
) -> ResolvedKernelPlan | None:
    """Resolve an outcome override, falling back to the policy default."""
    if policy is None:
        return None
    expression = policy.by_outcome.get(outcome, policy.default)
    return None if expression is None else resolve_kernel(expression, space)


def _parse_expression(
    expression: object,
    space: Space,
    *,
    path: str,
) -> _Node:
    if not isinstance(expression, dict):
        raise ValueError(f"{path} must be a JSON object")
    object_expression = cast(dict[str, object], expression)
    if "kernel" in object_expression:
        return _parse_leaf(object_expression, space, path=path)
    if "op" in object_expression:
        return _parse_composite(object_expression, space, path=path)
    raise ValueError(f"{path} must contain either 'kernel' or 'op'")


def _parse_leaf(
    expression: dict[str, object],
    space: Space,
    *,
    path: str,
) -> _Leaf:
    _validate_keys(expression, {"kernel", "dimensions", "nu"}, path)
    spec = _parse_leaf_spec(expression, path=path, allow_dimensions=True)
    dimensions_raw = expression.get("dimensions")
    if not isinstance(dimensions_raw, list) or not dimensions_raw:
        raise ValueError(f"{path}.dimensions must be a non-empty JSON array")
    dimensions: list[str] = []
    for name in dimensions_raw:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}.dimensions must contain non-empty strings")
        dimensions.append(name)
    if len(set(dimensions)) != len(dimensions):
        raise ValueError(f"{path}.dimensions must not contain duplicates")
    unknown = [name for name in dimensions if name not in space.names]
    if unknown:
        raise ValueError(
            f"{path}.dimensions contains unknown dimensions {unknown}; "
            f"allowed dimensions are {space.names}"
        )
    ordered = tuple(sorted(dimensions, key=space.index))
    _validate_compatibility(spec, ordered, space, path=path)
    return _Leaf(
        kind=spec.kind,
        dimensions=ordered,
        indices=tuple(space.index(name) for name in ordered),
        nu=spec.nu,
    )


def _parse_composite(
    expression: dict[str, object],
    space: Space,
    *,
    path: str,
) -> _Composite:
    _validate_keys(expression, {"op", "terms"}, path)
    op = expression.get("op")
    if op not in SUPPORTED_KERNEL_OPERATORS:
        raise ValueError(f"{path}.op must be 'add' or 'product', got {op!r}")
    terms = expression.get("terms")
    if not isinstance(terms, list) or len(terms) < 2:
        raise ValueError(f"{path}.terms must contain at least two expressions")
    parsed_terms = tuple(
        _parse_expression(term, space, path=f"{path}.terms[{index}]")
        for index, term in enumerate(terms)
    )
    normalized_op = cast(KernelOperator, op)
    flattened: list[_Node] = []
    for term in parsed_terms:
        if isinstance(term, _Composite) and term.op == normalized_op:
            flattened.extend(term.terms)
        else:
            flattened.append(term)
    return _Composite(op=normalized_op, terms=tuple(flattened))


def _compile_grouped_shorthand(
    expression: KernelExpression,
    space: Space,
) -> _Node:
    path = "kernel"
    _validate_keys(expression, {"composition", "default", "by_dimension"}, path)
    composition = expression.get("composition")
    if composition not in SUPPORTED_KERNEL_OPERATORS:
        raise ValueError(
            f"kernel.composition must be 'add' or 'product', got {composition!r}"
        )
    default_raw = expression.get("default")
    if not isinstance(default_raw, dict):
        raise ValueError("kernel.default must be a JSON object")
    default = _parse_leaf_spec(default_raw, path="kernel.default")
    by_dimension_raw = expression.get("by_dimension", {})
    if not isinstance(by_dimension_raw, dict):
        raise ValueError("kernel.by_dimension must be a JSON object")
    if any(not isinstance(name, str) for name in by_dimension_raw):
        raise ValueError("kernel.by_dimension keys must be dimension names")
    by_dimension = cast(dict[str, object], by_dimension_raw)
    unknown = [name for name in by_dimension if name not in space.names]
    if unknown:
        raise ValueError(
            f"kernel.by_dimension contains unknown dimensions {unknown}; "
            f"allowed dimensions are {space.names}"
        )

    categorical_names = {space.names[index] for index in space.cat_dims}
    grouped: dict[_LeafSpec, list[str]] = {}
    for name in space.names:
        if name not in by_dimension:
            spec = (
                _LeafSpec(kind="categorical") if name in categorical_names else default
            )
        else:
            raw_spec = by_dimension[name]
            if not isinstance(raw_spec, dict):
                raise ValueError(f"kernel.by_dimension.{name} must be a JSON object")
            spec = _parse_leaf_spec(raw_spec, path=f"kernel.by_dimension.{name}")
        _validate_compatibility(spec, (name,), space, path=f"kernel dimension '{name}'")
        grouped.setdefault(spec, []).append(name)

    leaves = tuple(
        _Leaf(
            kind=spec.kind,
            dimensions=tuple(names),
            indices=tuple(space.index(name) for name in names),
            nu=spec.nu,
        )
        for spec, names in grouped.items()
    )
    if not leaves:
        raise ValueError("kernel shorthand requires a non-empty search space")
    if len(leaves) == 1:
        return leaves[0]
    return _Composite(op=cast(KernelOperator, composition), terms=leaves)


def _parse_leaf_spec(
    expression: dict[str, object],
    *,
    path: str,
    allow_dimensions: bool = False,
) -> _LeafSpec:
    allowed = {"kernel", "nu"}
    if allow_dimensions:
        allowed.add("dimensions")
    _validate_keys(expression, allowed, path)
    kind = expression.get("kernel")
    if kind not in SUPPORTED_KERNEL_KINDS:
        raise ValueError(
            f"{path}.kernel must be 'matern', 'rbf', or 'categorical', got {kind!r}"
        )
    if kind != "matern":
        if "nu" in expression:
            raise ValueError(f"{path}.nu is only valid for a matern kernel")
        return _LeafSpec(kind=cast(KernelKind, kind))
    nu = expression.get("nu", DEFAULT_MATERN_NU)
    if isinstance(nu, bool) or not isinstance(nu, (int, float)):
        raise ValueError(f"{path}.nu must be one of {SUPPORTED_MATERN_NU}")
    nu = float(nu)
    if nu not in SUPPORTED_MATERN_NU:
        raise ValueError(f"{path}.nu must be one of {SUPPORTED_MATERN_NU}")
    return _LeafSpec(kind="matern", nu=nu)


def _validate_compatibility(
    spec: _LeafSpec,
    dimensions: tuple[str, ...],
    space: Space,
    *,
    path: str,
) -> None:
    categorical_names = {space.names[index] for index in space.cat_dims}
    categorical = [name for name in dimensions if name in categorical_names]
    if spec.kind == "categorical" and len(categorical) != len(dimensions):
        raise ValueError(f"{path}: categorical kernels require unordered choices")
    if spec.kind != "categorical" and categorical:
        raise ValueError(
            f"{path}: {spec.kind} kernels cannot model unordered choices {categorical}"
        )


def _validate_keys(
    expression: dict[str, object],
    allowed: set[str],
    path: str,
) -> None:
    invalid = sorted(str(key) for key in expression if key not in allowed)
    if invalid:
        raise ValueError(f"{path} contains unsupported fields {invalid}")


def _node_expression(node: _Node) -> KernelExpression:
    if isinstance(node, _Leaf):
        result: KernelExpression = {
            "kernel": node.kind,
            "dimensions": list(node.dimensions),
        }
        if node.kind == "matern":
            result["nu"] = node.nu
        return result
    return {
        "op": node.op,
        "terms": [_node_expression(term) for term in node.terms],
    }


def _build_unscaled(node: _Node) -> Kernel:
    if isinstance(node, _Leaf):
        if node.kind == "matern":
            return MaternKernel(
                nu=node.nu if node.nu is not None else DEFAULT_MATERN_NU,
                active_dims=node.indices,
                ard_num_dims=len(node.indices),
            )
        if node.kind == "rbf":
            return RBFKernel(
                active_dims=node.indices,
                ard_num_dims=len(node.indices),
            )
        return CategoricalKernel(
            active_dims=node.indices,
            ard_num_dims=len(node.indices),
        )
    children = [_build_unscaled(term) for term in node.terms]
    if node.op == "add":
        return AdditiveKernel(*(ScaleKernel(child) for child in children))
    return ProductKernel(*children)
