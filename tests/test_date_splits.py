"""Phase 3 tests: date-based split arithmetic.

Covers:
- ``parse_splits`` validation in ``config_utils``.
- ``get_train_val_dataloaders`` slicing on calendar dates (inclusive endpoints,
  disjointness, out-of-range error).
"""

import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from config_utils import parse_splits  # noqa: E402
from dataloader import get_train_val_dataloaders  # noqa: E402


def _make_dates(start_iso, n_days):
    return np.arange(
        np.datetime64(start_iso),
        np.datetime64(start_iso) + np.timedelta64(n_days, "D"),
    )


def _make_data_array(C, T, H=4, W=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((C, T, H, W)).astype(np.float32)


class ParseSplits(unittest.TestCase):
    def test_valid_splits_round_trip(self):
        cfg = {
            "splits": {
                "train_range": ["2005-01-01", "2017-12-31"],
                "val_range":   ["2018-01-01", "2019-12-31"],
                "test_range":  ["2020-01-01", "2024-12-31"],
            }
        }
        parsed = parse_splits(cfg)
        self.assertEqual(parsed["train_range"][0], np.datetime64("2005-01-01"))
        self.assertEqual(parsed["test_range"][1], np.datetime64("2024-12-31"))

    def test_missing_splits_raises(self):
        with self.assertRaises(ValueError):
            parse_splits({})

    def test_missing_field_raises(self):
        cfg = {"splits": {"train_range": ["2005-01-01", "2017-12-31"]}}
        with self.assertRaises(ValueError):
            parse_splits(cfg)

    def test_overlapping_train_val_raises(self):
        cfg = {
            "splits": {
                "train_range": ["2005-01-01", "2018-06-30"],
                "val_range":   ["2018-01-01", "2019-12-31"],
                "test_range":  ["2020-01-01", "2024-12-31"],
            }
        }
        with self.assertRaises(ValueError):
            parse_splits(cfg)

    def test_overlapping_val_test_raises(self):
        cfg = {
            "splits": {
                "train_range": ["2005-01-01", "2017-12-31"],
                "val_range":   ["2018-01-01", "2020-06-30"],
                "test_range":  ["2020-01-01", "2024-12-31"],
            }
        }
        with self.assertRaises(ValueError):
            parse_splits(cfg)

    def test_end_before_start_raises(self):
        cfg = {
            "splits": {
                "train_range": ["2017-12-31", "2005-01-01"],
                "val_range":   ["2018-01-01", "2019-12-31"],
                "test_range":  ["2020-01-01", "2024-12-31"],
            }
        }
        with self.assertRaises(ValueError):
            parse_splits(cfg)


class TrainValDateSlicing(unittest.TestCase):
    """Inclusive endpoints, disjoint slices, full coverage."""

    def test_inclusive_endpoints_full_coverage(self):
        T = 365
        dates = _make_dates("2010-01-01", T)
        data = _make_data_array(C=3, T=T)
        train_dl, val_dl = get_train_val_dataloaders(
            batch_size=4,
            data_array=data,
            num_prognostic=3,
            train_range=("2010-01-01", "2010-09-30"),
            val_range=("2010-10-01", "2010-12-31"),
            history_size=2,
            steps=1,
            dates=dates,
            num_workers=0,
            persistent_workers=False,
        )
        # Underlying datasets carry the sliced raw arrays. Their dates attribute
        # is what the inference loop uses to map indices back to calendar time.
        train_ds = train_dl.dataset
        val_ds = val_dl.dataset
        self.assertEqual(train_ds.dates[0], np.datetime64("2010-01-01"))
        self.assertEqual(train_ds.dates[-1], np.datetime64("2010-09-30"))
        self.assertEqual(val_ds.dates[0], np.datetime64("2010-10-01"))
        self.assertEqual(val_ds.dates[-1], np.datetime64("2010-12-31"))
        # Disjoint and exhaustive over the bundle window.
        train_set = set(train_ds.dates.tolist())
        val_set = set(val_ds.dates.tolist())
        self.assertEqual(len(train_set & val_set), 0)
        self.assertEqual(len(train_set) + len(val_set), T)

    def test_val_omitted_returns_none(self):
        T = 30
        dates = _make_dates("2010-01-01", T)
        data = _make_data_array(C=2, T=T)
        train_dl, val_dl = get_train_val_dataloaders(
            batch_size=2,
            data_array=data,
            num_prognostic=2,
            train_range=("2010-01-01", "2010-01-30"),
            history_size=2,
            steps=1,
            dates=dates,
            num_workers=0,
            persistent_workers=False,
        )
        self.assertIsNone(val_dl)

    def test_out_of_range_train_raises(self):
        T = 30
        dates = _make_dates("2010-01-01", T)
        data = _make_data_array(C=2, T=T)
        with self.assertRaises(ValueError):
            get_train_val_dataloaders(
                batch_size=2,
                data_array=data,
                num_prognostic=2,
                # bundle stops at 2010-01-30, but train asks for 2010-02-15.
                train_range=("2010-01-01", "2010-02-15"),
                history_size=2,
                steps=1,
                dates=dates,
                num_workers=0,
                persistent_workers=False,
            )

    def test_out_of_range_val_raises(self):
        T = 30
        dates = _make_dates("2010-01-01", T)
        data = _make_data_array(C=2, T=T)
        with self.assertRaises(ValueError):
            get_train_val_dataloaders(
                batch_size=2,
                data_array=data,
                num_prognostic=2,
                train_range=("2010-01-01", "2010-01-20"),
                # bundle stops at 2010-01-30, but val asks for 2010-02-10.
                val_range=("2010-01-21", "2010-02-10"),
                history_size=2,
                steps=1,
                dates=dates,
                num_workers=0,
                persistent_workers=False,
            )


if __name__ == "__main__":
    unittest.main()
