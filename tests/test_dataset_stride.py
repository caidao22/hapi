"""Unit tests for the ``dt`` sampling stride in ``GriddedDataset``.

Run with: ``python -m unittest tests.test_dataset_stride``.
"""

import os
import sys
import unittest

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dataloader import GriddedDataset  # noqa: E402


def _dataset(dt, T=20, history_size=2, future_size=3):
    # Each frame holds its own time index, so sampled windows reveal the stride.
    frames = np.arange(T, dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), np.float32)
    return GriddedDataset(
        [frames, frames + 100.0],
        torch.float32,
        num_prognostic=1,
        num_forcing=1,
        dt=dt,
        history_size=history_size,
        future_size=future_size,
    )


class TestDatasetStride(unittest.TestCase):
    def test_dt1_is_contiguous(self):
        ds = _dataset(dt=1)
        x, y, idx = ds[4]
        self.assertEqual(x[:, 0, 0, 0].tolist(), [4.0, 5.0])
        self.assertEqual(y[:, 0, 0, 0].tolist(), [6.0, 7.0, 8.0])
        self.assertEqual(idx.tolist(), [6, 7, 8])

    def test_dt3_strides_history_and_targets(self):
        ds = _dataset(dt=3)
        x, y, idx = ds[1]
        self.assertEqual(x[:, 0, 0, 0].tolist(), [1.0, 4.0])
        self.assertEqual(y[:, 0, 0, 0].tolist(), [7.0, 10.0, 13.0])
        self.assertEqual(y[:, 1, 0, 0].tolist(), [107.0, 110.0, 113.0])
        self.assertEqual(idx.tolist(), [7, 10, 13])

    def test_length_keeps_last_window_in_bounds(self):
        for dt in (1, 2, 3):
            ds = _dataset(dt=dt)
            span = (ds.history_size + ds.future_size - 1) * dt
            self.assertEqual(len(ds), 20 - span)
            _, _, idx = ds[len(ds) - 1]
            self.assertEqual(idx[-1].item(), 19)
            self.assertEqual(len(idx), ds.future_size)


if __name__ == "__main__":
    unittest.main()
