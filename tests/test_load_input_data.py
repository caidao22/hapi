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

from input_data import InputBundle, _source_key, load_input_data  # noqa: E402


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
    write_masks=True,
    scale=1.0,
):
    """Lay out a fake ``inputdir`` with per-variable ``.npy`` files.

    Returns ``(config, expected)`` where ``expected`` carries the raw arrays
    written to disk so tests can compare against them. By default also writes
    ``masks.npz`` since ``load_input_data`` now requires it as a dataset
    artifact (built offline by ``data/build_dataset_masks.py``).
    """
    rng = np.random.default_rng(seed)
    expected = {}
    for var in dynamic_vars:
        arr = (scale * rng.standard_normal((T, H, W))).astype(np.float32)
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
    in_variables = list(dynamic_vars) + list(static_vars)
    if write_masks:
        per_var = {}
        for var in dynamic_vars:
            per_var[var] = np.invert(np.all(expected[var] == 0, axis=0))
        for var in static_vars:
            per_var[var] = expected[var] != 0
        np.savez(os.path.join(tmpdir, "masks.npz"), **per_var)
    config = {
        "inputdir": tmpdir,
        "step_interval_tag": TAG,
        "file_label": RANGE_LABEL,
        "in_variables": in_variables,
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
                config, date_range=date_range, verbose=False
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
                    verbose=False,
                )

    def test_out_of_bounds_range_warns_and_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, expected = _write_synthetic_inputdir(tmp, T=20)
            with self.assertWarns(RuntimeWarning):
                bundle = load_input_data(
                    config,
                    date_range=(_date(-2), _date(25)),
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
    """When ``mmapdir`` is set, the local-main rank copies files into a
    per-source subdirectory; a second call with an unchanged source must skip
    the recopy, and any change of source must force one."""

    def _scratch_file(self, mm_tmp, in_tmp, var):
        return os.path.join(
            mm_tmp, _source_key(in_tmp), f"{var}_{TAG}_{RANGE_LABEL}.npy"
        )

    def test_mmapdir_copies_then_caches(self):
        with tempfile.TemporaryDirectory() as in_tmp, tempfile.TemporaryDirectory() as mm_tmp:
            config, _ = _write_synthetic_inputdir(in_tmp, T=12)
            config["mmapdir"] = mm_tmp
            full = (_date(0), _date(11))

            bundle1 = load_input_data(
                config, date_range=full, verbose=False
            )
            for var in ("river_discharge", "runoff", "snow"):
                self.assertTrue(
                    os.path.exists(self._scratch_file(mm_tmp, in_tmp, var))
                )
            self.assertIsInstance(bundle1.data_array, list)
            self.assertEqual(len(bundle1.data_array), 3)

            mtimes_before = {
                var: os.path.getmtime(self._scratch_file(mm_tmp, in_tmp, var))
                for var in ("river_discharge", "runoff", "snow")
            }
            bundle2 = load_input_data(
                config, date_range=full, verbose=False
            )
            for var, mt in mtimes_before.items():
                self.assertEqual(
                    os.path.getmtime(self._scratch_file(mm_tmp, in_tmp, var)),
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
                config, date_range=full, verbose=False
            )
            target = self._scratch_file(mm_tmp, in_tmp, "runoff")
            with open(target, "r+b") as f:
                f.truncate(os.path.getsize(target) - 1)
            bad_size = os.path.getsize(target)
            load_input_data(
                config, date_range=full, verbose=False
            )
            self.assertNotEqual(os.path.getsize(target), bad_size)

    def test_two_datasets_do_not_share_scratch(self):
        """Two dataset dirs with identical file names must not collide.

        ``5km`` and ``conus_5km`` produce identically-named arrays of identical
        size, so under a flat scratch namespace a copy of one served requests
        for the other. The size/mtime check could not catch it either: the
        stale copy came from the *newer* file, so ``dst_mtime < src_mtime`` was
        false and no recopy fired.
        """
        with tempfile.TemporaryDirectory() as a_tmp, \
             tempfile.TemporaryDirectory() as b_tmp, \
             tempfile.TemporaryDirectory() as mm_tmp:
            cfg_a, _ = _write_synthetic_inputdir(a_tmp, T=12)
            cfg_b, _ = _write_synthetic_inputdir(b_tmp, T=12, scale=7.0)
            cfg_a["mmapdir"] = mm_tmp
            cfg_b["mmapdir"] = mm_tmp
            full = (_date(0), _date(11))

            bundle_a = load_input_data(cfg_a, date_range=full, verbose=False)
            bundle_b = load_input_data(cfg_b, date_range=full, verbose=False)

            # B must not be served A's cached bytes.
            self.assertFalse(
                np.array_equal(
                    np.asarray(bundle_a.data_array[0]),
                    np.asarray(bundle_b.data_array[0]),
                ),
                "second dataset was served the first dataset's scratch copy",
            )
            # And each must match its own source.
            for cfg, bundle in ((cfg_a, bundle_a), (cfg_b, bundle_b)):
                src = np.load(
                    os.path.join(
                        cfg["inputdir"],
                        f"river_discharge_{TAG}_{RANGE_LABEL}.npy",
                    )
                )
                np.testing.assert_array_equal(
                    np.asarray(bundle.data_array[0]), src
                )

    def test_allow_scratch_copy_false_skips_copy(self):
        """Inference passes ``allow_scratch_copy=False``: even with ``mmapdir``
        set, no scratch copy is made and only the requested slice is read
        directly from ``inputdir`` (the direct-slice branch)."""
        with tempfile.TemporaryDirectory() as in_tmp, tempfile.TemporaryDirectory() as mm_tmp:
            config, _ = _write_synthetic_inputdir(in_tmp, T=12)
            config["mmapdir"] = mm_tmp
            sub = (_date(3), _date(7))  # strict sub-range, like a test window

            bundle = load_input_data(
                config, date_range=sub, verbose=False, allow_scratch_copy=False
            )

            # No scratch namespace/files created at all.
            self.assertFalse(
                os.path.exists(os.path.join(mm_tmp, _source_key(in_tmp))),
                "allow_scratch_copy=False must not copy to scratch",
            )
            # Direct branch returns a single (C, T, H, W) ndarray, not a list,
            # and its time axis spans only the requested slice, not all of T.
            self.assertIsInstance(bundle.data_array, np.ndarray)
            self.assertEqual(bundle.data_array.shape[1], 5)  # _date(3)..(7) incl.
            for k, var in enumerate(("river_discharge", "runoff", "snow")):
                src = np.load(
                    os.path.join(in_tmp, f"{var}_{TAG}_{RANGE_LABEL}.npy"),
                    mmap_mode="r",
                )
                np.testing.assert_array_equal(bundle.data_array[k], src[3:8])


class MaskFileContract(unittest.TestCase):
    """``masks.npz`` is a required dataset artifact built by
    ``data/build_dataset_masks.py``. Runtime reads it by variable name and
    never writes it. Missing file or missing variables must raise."""

    def test_missing_mask_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=10, write_masks=False)
            full = (_date(0), _date(9))
            with self.assertRaises(FileNotFoundError):
                load_input_data(config, date_range=full, verbose=False)

    def test_missing_variable_in_mask_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=10)
            # Rewrite masks.npz without one of the variables the config asks for.
            cache_path = os.path.join(tmp, "masks.npz")
            with np.load(cache_path) as cache:
                kept = {k: cache[k] for k in cache.files if k != "snow"}
            np.savez(cache_path, **kept)
            full = (_date(0), _date(9))
            with self.assertRaises(ValueError):
                load_input_data(config, date_range=full, verbose=False)

    def test_reordered_variables_load_in_requested_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, expected = _write_synthetic_inputdir(tmp, T=10)
            # Name-keyed mask file supports any ordering of the same variables.
            new_order = ["runoff", "river_discharge", "snow", "dem"]
            config["in_variables"] = new_order
            full = (_date(0), _date(9))
            bundle = load_input_data(config, date_range=full, verbose=False)
            self.assertEqual(bundle.variables, new_order)
            for k, var in enumerate(new_order[:-1]):  # dynamic vars
                expected_mask = np.invert(np.all(expected[var] == 0, axis=0))
                np.testing.assert_array_equal(bundle.masks[k], expected_mask)
            np.testing.assert_array_equal(
                bundle.masks[-1], expected["dem"] != 0
            )

    def test_runtime_never_writes_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=10)
            cache_path = os.path.join(tmp, "masks.npz")
            mt_before = os.path.getmtime(cache_path)
            full = (_date(0), _date(9))
            load_input_data(config, date_range=full, verbose=False)
            self.assertEqual(os.path.getmtime(cache_path), mt_before)


class BundleShape(unittest.TestCase):
    """``InputBundle`` should expose every field the migrated callers expect."""

    def test_bundle_has_all_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = _write_synthetic_inputdir(tmp, T=15)
            bundle = load_input_data(
                config,
                date_range=(_date(0), _date(14)),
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
