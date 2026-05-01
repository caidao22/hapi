"""Phase 4 tests: ``get_test_dataloader`` fail-fast on missing/mismatched stats.

Inference must not silently recompute normalization stats from the test slice
or overwrite the training cache when the variables list shifts.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch  # noqa: E402

from dataloader import get_test_dataloader, get_train_val_dataloaders  # noqa: E402


def _make_data(C=3, T=20, H=4, W=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((C, T, H, W)).astype(np.float32)


def _make_dates(start_iso, n_days):
    return np.arange(
        np.datetime64(start_iso),
        np.datetime64(start_iso) + np.timedelta64(n_days, "D"),
    )


def _train_to_make_stats(stats_path, variables):
    """Drive ``get_train_val_dataloaders`` once so ``stats_path`` is populated."""
    T = 20
    data = _make_data(C=len(variables), T=T)
    dates = _make_dates("2020-01-01", T)
    get_train_val_dataloaders(
        batch_size=2,
        data_array=data,
        num_prognostic=len(variables),
        train_range=("2020-01-01", "2020-01-15"),
        val_range=("2020-01-16", "2020-01-20"),
        history_size=2,
        steps=1,
        dates=dates,
        stats_path=stats_path,
        variables=variables,
        num_workers=0,
        persistent_workers=False,
    )


class TestStatsFailFast(unittest.TestCase):
    def test_missing_stats_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = os.path.join(tmp, "normalization_stats.npz")
            data = _make_data()
            dates = _make_dates("2020-01-01", 20)
            with self.assertRaises(FileNotFoundError):
                get_test_dataloader(
                    batch_size=2,
                    data_array=data,
                    num_prognostic=3,
                    history_size=2,
                    steps=1,
                    dates=dates,
                    stats_path=stats_path,
                    variables=["a", "b", "c"],
                    num_workers=0,
                )

    def test_variables_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = os.path.join(tmp, "normalization_stats.npz")
            _train_to_make_stats(stats_path, ["a", "b", "c"])
            self.assertTrue(os.path.exists(stats_path))

            data = _make_data(C=3)
            dates = _make_dates("2020-01-01", 20)
            with self.assertRaises(ValueError) as ctx:
                get_test_dataloader(
                    batch_size=2,
                    data_array=data,
                    num_prognostic=3,
                    history_size=2,
                    steps=1,
                    dates=dates,
                    stats_path=stats_path,
                    variables=["a", "b", "d"],  # 'd' didn't exist in training
                    num_workers=0,
                )
            msg = str(ctx.exception)
            self.assertIn("variables mismatch", msg)
            self.assertIn("'d'", msg)  # surfaces the offending variable

    def test_matching_stats_loads_successfully(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = os.path.join(tmp, "normalization_stats.npz")
            _train_to_make_stats(stats_path, ["a", "b", "c"])
            mtime_before = os.path.getmtime(stats_path)

            data = _make_data(C=3, seed=1)  # different data, same schema
            dates = _make_dates("2024-01-01", 20)
            dl = get_test_dataloader(
                batch_size=2,
                data_array=data,
                num_prognostic=3,
                history_size=2,
                steps=1,
                dates=dates,
                stats_path=stats_path,
                variables=["a", "b", "c"],
                num_workers=0,
            )
            self.assertIsNotNone(dl)
            # Stats file untouched (no silent recompute / overwrite).
            self.assertEqual(os.path.getmtime(stats_path), mtime_before)

    def test_stats_path_none_recomputes_silently(self):
        # The single escape hatch — useful for ad-hoc analyses where you
        # explicitly want test-slice stats and won't pollute the cache.
        data = _make_data()
        dates = _make_dates("2024-01-01", 20)
        dl = get_test_dataloader(
            batch_size=2,
            data_array=data,
            num_prognostic=3,
            history_size=2,
            steps=1,
            dates=dates,
            stats_path=None,
            variables=["a", "b", "c"],
            num_workers=0,
        )
        self.assertIsNotNone(dl)


if __name__ == "__main__":
    unittest.main()
