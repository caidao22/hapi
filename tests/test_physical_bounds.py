"""Unit tests for declared physical bounds (``build_bound_params``).

Every test builds a real ``GriddedDataset``, not a stub: the point of
``build_bound_params`` is that its constants come from the dataset's own
``norm_func``, and a stub would test the reimplementation instead.
"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataloader import GriddedDataset, build_bound_params  # noqa: E402
from config_utils import (  # noqa: E402
    normalize_variable_config,
    validate_variable_config,
)


def make_ds(custom_norm, centers, scales, nzmins, mins, maxs, arrays=None):
    """Minimal but real dataset carrying the stats the builder reads.

    ``arrays`` supplies real data for the case that scans it (a positive
    ``physical_min``); the all-zero default covers the rest.
    """
    n = len(custom_norm)
    if arrays is None:
        arrays = [np.zeros((4, 2, 2), dtype=np.float32) for _ in range(n)]
    ds = GriddedDataset(
        arrays,
        torch.float32,
        num_prognostic=n,
        custom_norm=list(custom_norm),
        history_size=1,
        future_size=1,
    )
    ds.set_centers_scales(torch.tensor(centers), torch.tensor(scales))
    ds.set_nonzeromins(torch.tensor(nzmins))
    ds.set_extrema(torch.tensor(mins), torch.tensor(maxs))
    return ds


def var(name, **kw):
    return dict(name=name, role="prognostic", **kw)


class TestLowerCutoff(unittest.TestCase):
    """One test per branch of the cutoff loop; the floor is a midpoint snap."""

    def test_zero_floor_uses_nzmin(self):
        # discharge: floor at 0 with real mass there, encoding step 0.0078125.
        ds = make_ds(["log1p"], [0.0], [1.0], [0.0078125], [0.0], [12432.0])
        b = build_bound_params(ds, 1, "cpu", [var("q", physical_min=0.0)])
        self.assertAlmostEqual(b.cutoff[0], 0.00390625, places=12)

    def test_data_clear_of_floor_uses_mins(self):
        # total_evaporation: declared floor -1, data never below -0.0194326.
        # The midpoint sits far below anything observed, so nothing moves.
        ds = make_ds(["std"], [-0.001], [0.002], [-0.0194326], [-0.0194326], [0.004])
        b = build_bound_params(ds, 1, "cpu", [var("e", physical_min=-1.0)])
        self.assertAlmostEqual(b.cutoff[0], -0.5097163, places=6)
        self.assertLess(b.cutoff[0], -0.0194326)

    def test_negative_floor_on_the_data_raises(self):
        # Padding is 0 and masks.npz means "nonzero somewhere", so a real zero
        # cannot be told from padding. Contrast the test above: same -1.0
        # floor, but there the data is clear of it and `mins` answers.
        ds = make_ds(["std"], [0.0], [1.0], [-1.0], [-1.0], [1.0])
        with self.assertRaisesRegex(ValueError, "padding"):
            build_bound_params(ds, 1, "cpu", [var("x", physical_min=-1.0)])

    def test_positive_floor_scans_for_the_first_value_above(self):
        # Neither statistic can answer: mins *is* the floor, and so is nzmins
        # once the floor is nonzero. The scan finds 0.75, ignoring padding.
        arr = np.zeros((4, 2, 2), dtype=np.float32)
        arr[:, 0, 0] = 0.5      # atom at the floor
        arr[:, 0, 1] = 0.75     # first value above
        arr[:, 1, 0] = 3.0
        ds = make_ds(["std"], [0.0], [1.0], [0.5], [0.5], [3.0], arrays=[arr])
        b = build_bound_params(ds, 1, "cpu", [var("x", physical_min=0.5)])
        self.assertAlmostEqual(b.cutoff[0], 0.625, places=12)
        self.assertGreater(b.cutoff[0], 0.5)   # not (0.5 + padding 0) / 2
        out = b.apply(torch.tensor([0.4, 0.6, 0.7]).view(1, 1, 1, 1, -1))
        for got, want in zip(out.flatten().tolist(), [0.5, 0.5, 0.7]):
            self.assertAlmostEqual(got, want, places=6)

    def test_nothing_above_the_floor_degenerates_to_pure_clip(self):
        # nzmins is +inf when a channel is uniformly zero: nothing to snap onto.
        ds = make_ds(["std"], [0.0], [1.0], [float("inf")], [0.0], [0.0])
        b = build_bound_params(ds, 1, "cpu", [var("z", physical_min=0.0)])
        self.assertAlmostEqual(b.cutoff[0], 0.0, places=12)


class TestApply(unittest.TestCase):
    def test_floor_snaps_and_ceiling_clips(self):
        # SWI post-clamp: norm 'na', so normalized space == physical space.
        ds = make_ds(["na"], [0.0], [1.0], [2.095476e-09], [0.0], [0.988327622])
        b = build_bound_params(
            ds, 1, "cpu", [var("swi", physical_min=0.0, physical_max=1.0)]
        )
        x = torch.tensor([-0.02, 0.0, 1e-10, 0.5, 0.995, 1.15]).view(1, 1, 1, 1, -1)
        out = b.apply(x).flatten().tolist()
        self.assertAlmostEqual(out[0], 0.0)      # negative -> floor
        self.assertAlmostEqual(out[1], 0.0)
        self.assertAlmostEqual(out[2], 0.0)      # below midpoint -> floor
        self.assertAlmostEqual(out[3], 0.5)      # untouched
        # 0.995 is above the (physical_max + data_max)/2 midpoint of 0.99416
        # but below 1.0. A symmetric snap would push it to 1.0, away from every
        # attainable target (nothing in the data exceeds 0.98833).
        self.assertAlmostEqual(out[4], 0.995)
        self.assertAlmostEqual(out[5], 1.0)      # only true excursions move

    def test_undeclared_side_is_inert(self):
        ds = make_ds(["log1p"], [0.0], [1.0], [0.0078125], [0.0], [12432.0])
        b = build_bound_params(ds, 1, "cpu", [var("q", physical_min=0.0)])
        big = float(np.log1p(1e9))
        x = torch.tensor([big]).view(1, 1, 1, 1, 1)
        self.assertAlmostEqual(float(b.apply(x)), big, places=5)

    def test_log1p_constants_go_through_norm_func(self):
        # The fill must be log1p(0) == 0, not the hand-derived -mean/std that
        # once wrote -0.0598 m3/s into 15% of in-mask cells.
        ds = make_ds(["log1p"], [3.5], [7.0], [0.0078125], [0.0], [12432.0])
        b = build_bound_params(ds, 1, "cpu", [var("q", physical_min=0.0)])
        self.assertAlmostEqual(float(b.lo_fill), 0.0, places=12)
        self.assertAlmostEqual(
            float(b.lo_threshold), float(np.log1p(0.00390625)), places=9
        )


class TestGuards(unittest.TestCase):
    def test_data_below_declared_min_raises(self):
        ds = make_ds(["na"], [0.0], [1.0], [-7.45e-08], [-7.45e-08], [0.988])
        with self.assertRaisesRegex(ValueError, "physical_min"):
            build_bound_params(
                ds, 1, "cpu", [var("swi", physical_min=0.0, physical_max=1.0)]
            )

    def test_data_above_declared_max_raises(self):
        ds = make_ds(["na"], [0.0], [1.0], [1e-9], [0.0], [1.4])
        with self.assertRaisesRegex(ValueError, "physical_max"):
            build_bound_params(
                ds, 1, "cpu", [var("swi", physical_min=0.0, physical_max=1.0)]
            )

    def test_log1p_bound_at_or_below_minus_one_raises(self):
        ds = make_ds(["log1p"], [0.0], [1.0], [0.0078125], [-1.0], [10.0])
        with self.assertRaisesRegex(ValueError, "log1p"):
            build_bound_params(ds, 1, "cpu", [var("q", physical_min=-1.0)])


class TestConfigValidation(unittest.TestCase):
    def _cfg(self, **kw):
        return {"variables": [dict(name="q", role="prognostic", **kw)]}

    def test_bounds_are_optional(self):
        cfg = validate_variable_config(normalize_variable_config(self._cfg()))
        self.assertNotIn("physical_min", cfg["variables"][0])

    def test_non_numeric_bound_raises(self):
        # bool included: it is an int subclass, so a naive isinstance passes it.
        for bad in ("zero", True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "non-numeric"):
                validate_variable_config(
                    normalize_variable_config(self._cfg(physical_min=bad))
                )

    def test_inverted_bounds_raise(self):
        with self.assertRaisesRegex(ValueError, "physical_min"):
            validate_variable_config(
                normalize_variable_config(self._cfg(physical_min=1.0, physical_max=0.0))
            )

    def test_bounds_survive_role_reordering(self):
        # normalize_variable_config reorders to prognostic -> forcing -> static.
        # Bounds ride on the variable dict, so they follow their variable.
        cfg = normalize_variable_config({
            "variables": [
                dict(name="dem", role="static", norm="std"),
                dict(name="swi", role="prognostic", norm="na",
                     physical_min=0.0, physical_max=1.0),
            ]
        })
        cfg = validate_variable_config(cfg)
        self.assertEqual(cfg["in_variables"][0], "swi")
        self.assertEqual(cfg["variables"][0]["physical_max"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
