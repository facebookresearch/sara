# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Contributor: pbrunzema
"""Tests for the two-encoding mixed search-space implementation.

Contract under test:
- Each parameter maps to exactly ONE model-encoding column (no one-hot).
- Model encoding = unit transform only (log for log-scale, level index for
  choices). Normalization to [0,1] is BoTorch's job, driven by current bounds.
- ``cont_dims`` (continuous / int / ordered-choice) vs ``cat_dims`` (unordered
  choice) partition the columns; cat dims feed MixedSingleTaskGP's kernel.
- ``model_bounds`` is recomputed per fit and accepts current-bounds overrides.
- ``decode`` inverts ``encode`` (rounding ints / choices, inverting log).
"""

from __future__ import annotations

import math
import unittest

import torch
from lenz.space import Space
from lenz.types import Choice, Range


def _mixed_space() -> Space:
    return Space(
        {
            "x": Range(0.0, 10.0),
            "lr": Range(1e-4, 1e-1, log_scale=True),
            "n": Range(1, 8, type="int"),
            "opt": Choice(["sgd", "adam", "rmsprop"]),
            "size": Choice([8, 16, 32], ordered=True),
        }
    )


class SpaceLayoutTest(unittest.TestCase):
    def test_column_order_is_insertion_order(self) -> None:
        space = _mixed_space()
        self.assertEqual(space.names, ["x", "lr", "n", "opt", "size"])
        self.assertEqual(space.dim, 5)

    def test_cont_and_cat_dims_partition_columns(self) -> None:
        space = _mixed_space()
        # continuous, log, int, ordered-choice all normalize as continuous
        self.assertEqual(space.cont_dims, [0, 1, 2, 4])
        # only the unordered choice is a categorical dim
        self.assertEqual(space.cat_dims, [3])

    def test_has_categoricals(self) -> None:
        self.assertTrue(_mixed_space().has_categoricals)
        self.assertFalse(Space({"x": Range(0.0, 1.0)}).has_categoricals)


class SpaceEncodeTest(unittest.TestCase):
    def test_continuous_passthrough(self) -> None:
        space = Space({"x": Range(0.0, 10.0)})
        row = space.encode({"x": 5.0})
        self.assertAlmostEqual(row[0].item(), 5.0)

    def test_log_scale_encodes_log10(self) -> None:
        space = Space({"lr": Range(1e-4, 1e-1, log_scale=True)})
        row = space.encode({"lr": 1e-2})
        self.assertAlmostEqual(row[0].item(), -2.0)

    def test_integer_encodes_as_float(self) -> None:
        space = Space({"n": Range(1, 8, type="int")})
        row = space.encode({"n": 4})
        self.assertAlmostEqual(row[0].item(), 4.0)

    def test_unordered_choice_encodes_level_index(self) -> None:
        space = Space({"opt": Choice(["sgd", "adam", "rmsprop"])})
        self.assertAlmostEqual(space.encode({"opt": "sgd"})[0].item(), 0.0)
        self.assertAlmostEqual(space.encode({"opt": "rmsprop"})[0].item(), 2.0)

    def test_ordered_choice_encodes_level_index(self) -> None:
        space = Space({"size": Choice([8, 16, 32], ordered=True)})
        self.assertAlmostEqual(space.encode({"size": 16})[0].item(), 1.0)

    def test_full_mixed_row(self) -> None:
        space = _mixed_space()
        row = space.encode({"x": 5.0, "lr": 1e-2, "n": 4, "opt": "adam", "size": 16})
        self.assertEqual(row.shape, (5,))
        self.assertEqual(row.dtype, torch.double)
        expected = [5.0, -2.0, 4.0, 1.0, 1.0]
        self.assertEqual([round(v, 6) for v in row.tolist()], expected)

    def test_encode_batch_shape(self) -> None:
        space = _mixed_space()
        configs = [
            {"x": 1.0, "lr": 1e-3, "n": 2, "opt": "sgd", "size": 8},
            {"x": 9.0, "lr": 1e-1, "n": 8, "opt": "adam", "size": 32},
        ]
        batch = space.encode_batch(configs)
        self.assertEqual(batch.shape, (2, 5))

    def test_encode_missing_param_raises(self) -> None:
        space = Space({"x": Range(0.0, 1.0)})
        with self.assertRaises(KeyError):
            space.encode({})


class SpaceDecodeTest(unittest.TestCase):
    def test_roundtrip_identity(self) -> None:
        space = _mixed_space()
        config = {"x": 5.0, "lr": 1e-2, "n": 4, "opt": "adam", "size": 16}
        decoded = space.decode(space.encode(config))
        self.assertAlmostEqual(decoded["x"], 5.0)
        self.assertAlmostEqual(decoded["lr"], 1e-2)
        self.assertEqual(decoded["n"], 4)
        self.assertEqual(decoded["opt"], "adam")
        self.assertEqual(decoded["size"], 16)

    def test_decode_rounds_integer(self) -> None:
        space = Space({"n": Range(1, 8, type="int")})
        self.assertEqual(space.decode(torch.tensor([3.4], dtype=torch.double))["n"], 3)
        self.assertEqual(space.decode(torch.tensor([3.6], dtype=torch.double))["n"], 4)

    def test_decode_snaps_stepped_int_to_grid(self) -> None:
        # a stepped int decodes to the nearest grid level, not the nearest integer
        space = Space({"k": Range(0, 100, step=4, type="int")})  # grid 0,4,…,100
        self.assertEqual(space.decode(torch.tensor([7.0], dtype=torch.double))["k"], 8)
        self.assertEqual(
            space.decode(torch.tensor([13.0], dtype=torch.double))["k"], 12
        )

    def test_decode_snaps_stepped_float_to_grid(self) -> None:
        space = Space({"t": Range(0.0, 1.0, step=0.25)})  # grid 0,.25,.5,.75,1
        self.assertAlmostEqual(
            space.decode(torch.tensor([0.31], dtype=torch.double))["t"], 0.25
        )
        self.assertAlmostEqual(
            space.decode(torch.tensor([0.4], dtype=torch.double))["t"], 0.5
        )

    def test_decode_rounds_choice_index(self) -> None:
        space = Space({"opt": Choice(["sgd", "adam", "rmsprop"])})
        self.assertEqual(
            space.decode(torch.tensor([1.4], dtype=torch.double))["opt"], "adam"
        )

    def test_decode_clamps_out_of_range_choice(self) -> None:
        space = Space({"opt": Choice(["sgd", "adam"])})
        self.assertEqual(
            space.decode(torch.tensor([5.0], dtype=torch.double))["opt"], "adam"
        )
        self.assertEqual(
            space.decode(torch.tensor([-3.0], dtype=torch.double))["opt"], "sgd"
        )


class SpaceBoundsTest(unittest.TestCase):
    def test_model_bounds_shape_and_values(self) -> None:
        space = _mixed_space()
        bounds = space.model_bounds()
        self.assertEqual(bounds.shape, (2, 5))
        lower = [round(v, 6) for v in bounds[0].tolist()]
        upper = [round(v, 6) for v in bounds[1].tolist()]
        # x:[0,10] lr:[log10(1e-4),log10(1e-1)]=[-4,-1] n:[1,8] opt:[0,2] size:[0,2]
        self.assertEqual(lower, [0.0, -4.0, 1.0, 0.0, 0.0])
        self.assertEqual(upper, [10.0, -1.0, 8.0, 2.0, 2.0])

    def test_model_bounds_overrides_continuous(self) -> None:
        space = _mixed_space()
        bounds = space.model_bounds(overrides={"x": [2.0, 4.0]})
        self.assertAlmostEqual(bounds[0, 0].item(), 2.0)
        self.assertAlmostEqual(bounds[1, 0].item(), 4.0)
        # untouched dims keep original bounds
        self.assertAlmostEqual(bounds[1, 2].item(), 8.0)

    def test_model_bounds_override_log_param_in_original_units(self) -> None:
        space = Space({"lr": Range(1e-4, 1e-1, log_scale=True)})
        bounds = space.model_bounds(overrides={"lr": [1e-3, 1e-2]})
        self.assertAlmostEqual(bounds[0, 0].item(), -3.0)
        self.assertAlmostEqual(bounds[1, 0].item(), -2.0)


class SpaceDiscreteLevelsTest(unittest.TestCase):
    def test_discrete_levels_for_int_and_choices(self) -> None:
        space = _mixed_space()
        levels = space.discrete_levels()
        # continuous dims absent
        self.assertNotIn(0, levels)
        self.assertNotIn(1, levels)
        self.assertEqual(levels[2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        self.assertEqual(levels[3], [0.0, 1.0, 2.0])
        self.assertEqual(levels[4], [0.0, 1.0, 2.0])


class SpaceLogIntTest(unittest.TestCase):
    """Regression: a log-scale integer dim (e.g. LCBench batch_size 16..512 log)
    must keep its discrete grid in MODEL (log10) units, so the optimizer never
    proposes an original-unit level that decode then blows up via 10**level."""

    def _bs(self) -> Space:
        return Space({"batch_size": Range(16, 512, type="int", log_scale=True)})

    def test_discrete_levels_in_log_units(self) -> None:
        space = self._bs()
        levels = space.discrete_levels()[0]
        lo, hi = space.model_bounds()[0, 0].item(), space.model_bounds()[1, 0].item()
        # every grid level lies within the (log10) model bounds
        self.assertTrue(all(lo - 1e-9 <= v <= hi + 1e-9 for v in levels), levels)
        self.assertAlmostEqual(min(levels), math.log10(16))
        self.assertAlmostEqual(max(levels), math.log10(512))

    def test_decode_stays_in_range_no_overflow(self) -> None:
        space = self._bs()
        # a model value at the top of the log range decodes to <= 512, not 10**2.7e2
        top = space.model_bounds()[1, 0].item()
        self.assertLessEqual(
            space.decode(torch.tensor([top], dtype=torch.double))["batch_size"], 512
        )
        # an interior model value decodes to a sane integer in [16, 512]
        for mv in (math.log10(16), math.log10(50), math.log10(200), math.log10(512)):
            bs = space.decode(torch.tensor([mv], dtype=torch.double))["batch_size"]
            self.assertIsInstance(bs, int)
            self.assertGreaterEqual(bs, 16)
            self.assertLessEqual(bs, 512)

    def test_encode_decode_roundtrip(self) -> None:
        space = self._bs()
        for v in (16, 32, 64, 128, 256, 512):
            self.assertEqual(
                space.decode(space.encode({"batch_size": v}))["batch_size"], v
            )


class SpaceDomainTest(unittest.TestCase):
    def test_domain_returns_original_range_bounds(self) -> None:
        space = _mixed_space()
        domain = space.domain()
        self.assertEqual(domain["x"], (0.0, 10.0))
        # original units, not log-transformed
        self.assertEqual(domain["lr"], (1e-4, 1e-1))
        self.assertEqual(domain["n"], (1.0, 8.0))
        # choices are not continuous ranges — excluded
        self.assertNotIn("opt", domain)
        self.assertNotIn("size", domain)


class SpaceConstructionTest(unittest.TestCase):
    def test_from_spec_rejects_unknown_range_type(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "type must be 'float' or 'int'",
        ):
            Space.from_spec(
                {
                    "x": {
                        "kind": "range",
                        "lower": 0,
                        "upper": 1,
                        "type": "number",
                    }
                }
            )

    def test_log_scale_nonpositive_bound_raises(self) -> None:
        with self.assertRaises(ValueError):
            Space({"lr": Range(0.0, 1.0, log_scale=True)})

    def test_empty_choice_raises(self) -> None:
        with self.assertRaises(ValueError):
            Space({"c": Choice([])})
