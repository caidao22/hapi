"""Synthetic unit tests for ``load_input_data`` (Phase 2/3 dataloader refactor).

Run with: ``python -m unittest tests.test_load_input_data``.

Each test builds a tiny ``inputdir`` of ``.npy`` files in a temp directory so
the suite stays hermetic and sub-second.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from input_data import InputBundle, load_input_data  # noqa: E402


TAG = "1d"
RANGE_LABEL = "2005-2024"
START_DATE = np.datetime64("2005-01-01")


def _date(offset):
    """Return the YYYY-MM-DD string ``offset`` days after the synthetic start."""
    return str(START_DATE + np.timedelta64(offset, "D"))


def _write_synthetic_inputdir(
    tmpdir,
    *,
    T=20,
    H=8,
    W=8,
    dynamic_vars=("river_discharge", "runoff", "snow"),
    static_vars=("dem",),
    seed=0,
):
    """Lay out a fake ``inputdir`` with per-variable ``.npy`` files.

    Returns ``(config, expected)`` where ``expected`` carries the raw arrays
    written to disk so tests can compare against them.
    """
    rng = np.random.default_rng(seed)
    expected = {}
    for var in dynamic_vars:
        arr = rng.standard_normal((T, H, W)).astype(np.float32)
        # Force a couple of always-zero columns so the mask is non-trivial.
        arr[:, 0, :] = 0.0
        expected[var] = arr
        np.save(os.path.join(tmpdir, f"{var}_{TAG}_{RANGE_LABEL}.npy"), arr)
    for var in static_vars:
        sf = rng.standard_normal((H, W)).astype(np.float32)
        sf[0, 0] = 0.0
        expected[var] = sf
        np.save(os.path.join(tmpdir, f"{var}_{TAG}_{RANGE_LABEL}.npy"), sf)
    dates = np.arange(START_DATE, START_DATE + np.timedelta64(T, "D"))
    np.save(os.path.join(tmpdir, f"date_{TAG}_{RANGE_LABEL}.npy"), dates)
    np.save(
        os.path.join(tmpdir, f"lat_{TAG}_{RANGE_LABEL}.npy"),
        np.linspace(20.0, 50.0, H).astype(np.float32),
    )
    np.save(
        os.path.join(tmpdir, f"lon_{TAG}_{RANGE_LABEL}.npy"),
        np.linspace(-130.0, -60.0, W).astype(np.float32),
    )
    expected["dates"] = dates
    config = {
        "inputdir": tmpdir,
        "step_interval_tag": TAG,
        "file_label": RANGE_LABEL,
        "in_variables": list(dynamic_vars) + list(static_vars),
        "num_static": len(static_vars),
        "num_forcing": 0,
    }
    return config, expected


class DateRangeSlicing(unittest.TestCase):
    """``date_range`` resolves to ``np.searchsorted`` indices, both endpoints inclusive."""

    def _check(self, date_range, expected_start, expected_end):
        with tempfile.TemporaryDirectory() as tmp:
            config, expected = _write_synthetic_inputdir(tmp, T=20)
            bundle = load_input_data(
                config, date_range=date_range, cache_masks=False, verbose=False
            )
            self.assertEqual(len(bundle.dates), expected_end - expected_start)
            self.assertEqual(bundle.dates[0], expected["dates"][expected_start])
            self.assertEqual(bundle.dates[-1], expected["dates"][expected_end - 1])
            for k, var in enumerate(("river_discharge", "runoff", "snow")):
                np.testing.assert_array_equal(
                    np.asarray(bundle.data_array[k]),
                    expected[var][expected_start:expected_end],
                )

    def test_full_range(self):
        # 2005-01-01 .. 2005-01-20 (T=20 days), inclusive on both ends.
        self._check((_date(0), _date(19)), 0, 20)

    def test_first_half(self):
        self._check((_date(0), _date(9)), 0, 10)

    def test_last_two(self):
        self._check((_date(18), _date(19)), 18, 20)

    def test_middle_band(self):
        self._check((_date(5), _date(14)), 5, 15)

    def test_single_day(self):
        # Inclusive endpoints — picking the same day on both sides yields one sample.
        self._check((_date(7), _date(7)), 7, 8)

    def test_empty_range_raises(self):
        # End strictly before start: searchsorted yields start_idx >= end_idx.
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=20)
            with self.assertRaises(ValueError):
                load_input_data(
                    config,
                    date_range=(_date(10), _date(5)),
                    cache_masks=False,
                    verbose=False,
                )

    def test_out_of_bounds_range_warns_and_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, expected = _write_synthetic_inputdir(tmp, T=20)
            with self.assertWarns(RuntimeWarning):
                bundle = load_input_data(
                    config,
                    date_range=(_date(-2), _date(25)),
                    cache_masks=False,
                    verbose=False,
                )
            self.assertEqual(bundle.dates[0], expected["dates"][0])
            self.assertEqual(bundle.dates[-1], expected["dates"][-1])


class MaskCorrectness(unittest.TestCase):
    """Mask construction must be byte-identical to the legacy inline code:
    ``np.invert(np.all(data == 0, axis=0))`` for dynamic vars,
    ``np.invert(sf == 0)`` for static fields."""

    def test_mask_matches_inline_logic(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, expected = _write_synthetic_inputdir(tmp, T=20)
            bundle = load_input_data(
                config,
                date_range=(_date(0), _date(19)),
                cache_masks=False,
                verbose=False,
            )
            dyn_vars = ("river_discharge", "runoff", "snow")
            static_vars = ("dem",)
            num_total = len(dyn_vars) + len(static_vars)
            ref = np.empty((num_total, 8, 8), dtype=bool)
            for k, var in enumerate(dyn_vars):
                ref[k] = np.all(expected[var] == 0, axis=0)
            for k, var in enumerate(static_vars):
                ref[len(dyn_vars) + k] = expected[var] == 0
            ref = np.invert(ref)
            np.testing.assert_array_equal(bundle.masks, ref)
            self.assertTrue(np.all(~bundle.masks[0, 0, :]))


class MmapBranch(unittest.TestCase):
    """When ``mmapdir`` is set, the local-main rank copies files; a second
    call with matching sizes must skip the recopy."""

    def test_mmapdir_copies_then_caches(self):
        with tempfile.TemporaryDirectory() as in_tmp, tempfile.TemporaryDirectory() as mm_tmp:
            config, _ = _write_synthetic_inputdir(in_tmp, T=12)
            config["mmapdir"] = mm_tmp
            full = (_date(0), _date(11))

            bundle1 = load_input_data(
                config, date_range=full, cache_masks=False, verbose=False
            )
            for var in ("river_discharge", "runoff", "snow"):
                self.assertTrue(
                    os.path.exists(os.path.join(mm_tmp, f"{var}_{TAG}_{RANGE_LABEL}.npy"))
                )
            self.assertIsInstance(bundle1.data_array, list)
            self.assertEqual(len(bundle1.data_array), 3)

            mtimes_before = {
                var: os.path.getmtime(
                    os.path.join(mm_tmp, f"{var}_{TAG}_{RANGE_LABEL}.npy")
                )
                for var in ("river_discharge", "runoff", "snow")
            }
            bundle2 = load_input_data(
                config, date_range=full, cache_masks=False, verbose=False
            )
            for var, mt in mtimes_before.items():
                self.assertEqual(
                    os.path.getmtime(os.path.join(mm_tmp, f"{var}_{TAG}_{RANGE_LABEL}.npy")),
                    mt,
                    f"{var} should not have been recopied",
                )
            for k in range(3):
                np.testing.assert_array_equal(
                    np.asarray(bundle1.data_array[k]),
                    np.asarray(bundle2.data_array[k]),
                )

    def test_mmapdir_recopies_on_size_mismatch(self):
        with tempfile.TemporaryDirectory() as in_tmp, tempfile.TemporaryDirectory() as mm_tmp:
            config, _ = _write_synthetic_inputdir(in_tmp, T=12)
            config["mmapdir"] = mm_tmp
            full = (_date(0), _date(11))
            load_input_data(
                config, date_range=full, cache_masks=False, verbose=False
            )
            target = os.path.join(mm_tmp, f"runoff_{TAG}_{RANGE_LABEL}.npy")
            with open(target, "ab") as f:
                f.truncate(os.path.getsize(target) - 1)
            bad_size = os.path.getsize(target)
            load_input_data(
                config, date_range=full, cache_masks=False, verbose=False
            )
            self.assertNotEqual(os.path.getsize(target), bad_size)


class MaskCacheRoundtrip(unittest.TestCase):
    """``cache_masks=True`` should write ``masks.npz`` on first call and
    reuse it on the second."""

    def test_cache_written_and_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=10)
            cache_path = os.path.join(tmp, "masks.npz")
            full = (_date(0), _date(9))
            self.assertFalse(os.path.exists(cache_path))
            b1 = load_input_data(
                config, date_range=full, cache_masks=True, verbose=False
            )
            self.assertTrue(os.path.exists(cache_path))
            mt = os.path.getmtime(cache_path)
            b2 = load_input_data(
                config, date_range=full, cache_masks=True, verbose=False
            )
            self.assertEqual(os.path.getmtime(cache_path), mt)
            np.testing.assert_array_equal(b1.masks, b2.masks)

    def test_cache_invalidated_on_variable_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=10)
            full = (_date(0), _date(9))
            load_input_data(
                config, date_range=full, cache_masks=True, verbose=False
            )
            # Reorder variables: cache key (variables list) no longer matches.
            config["in_variables"] = ["runoff", "river_discharge", "snow", "dem"]
            b = load_input_data(
                config, date_range=full, cache_masks=True, verbose=False
            )
            self.assertEqual(b.variables, ["runoff", "river_discharge", "snow", "dem"])


class BundleShape(unittest.TestCase):
    """``InputBundle`` should expose every field the migrated callers expect."""

    def test_bundle_has_all_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=15)
            bundle = load_input_data(
                config,
                date_range=(_date(0), _date(14)),
                cache_masks=False,
                verbose=False,
            )
            self.assertIsInstance(bundle, InputBundle)
            self.assertEqual(bundle.grid_size, (8, 8))
            self.assertEqual(
                bundle.variables, ["river_discharge", "runoff", "snow", "dem"]
            )
            self.assertEqual(bundle.variables[-1], "dem")
            self.assertEqual(len(bundle.static_fields), 1)
            self.assertEqual(bundle.static_fields[0].shape, (8, 8))
            self.assertEqual(bundle.lat.shape, (8,))
            self.assertEqual(bundle.lon.shape, (8,))
            self.assertEqual(bundle.dates.shape, (15,))
            self.assertEqual(bundle.masks.shape, (4, 8, 8))


if __name__ == "__main__":
    unittest.main()
