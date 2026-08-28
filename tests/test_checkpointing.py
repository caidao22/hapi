"""Unit tests for the on-disk checkpoint layout and the metrics journal.

``checkpointing`` is plain module functions over a directory, so these run
without a trainer, a model, or a GPU. The state dicts are one-key dicts: only
``epoch`` and ``best_val_metric`` are read back here.
"""
import csv
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import checkpointing as ckpt  # noqa: E402


def save(d, epoch, is_best=False, save_last=2, **extra):
    ckpt.save_checkpoint(d, dict(epoch=epoch, **extra), is_best, save_last=save_last)


def names(d):
    return sorted(n for n in os.listdir(d) if not os.path.islink(os.path.join(d, n)))


def resolves_to(d, best):
    return os.path.basename(os.readlink(ckpt.link_path(d, best)))


class TestNaming(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(ckpt.ckpt_name(722), "ckpt_00722.pth.tar")
        self.assertEqual(ckpt.ckpt_epoch("ckpt_00722.pth.tar"), 722)

    def test_rejects_non_checkpoints(self):
        for n in ("checkpoint.pth.tar", "ckpt_.pth.tar", "ckpt_abc.pth.tar", "metrics.csv"):
            self.assertIsNone(ckpt.ckpt_epoch(n), n)

    def test_epoch_beyond_five_digits(self):
        """%05d is a floor, not a cap -- a six-digit epoch must still round-trip."""
        self.assertEqual(ckpt.ckpt_epoch(ckpt.ckpt_name(123456)), 123456)


class TestRetention(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_keeps_newest_and_pinned_best(self):
        save(self.tmp, 1, is_best=True)
        for e in (2, 3, 4):
            save(self.tmp, e)
        # Newest 2 (3, 4) plus the pinned best (1); 2 is evicted.
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [1, 3, 4])
        self.assertEqual(resolves_to(self.tmp, False), "ckpt_00004.pth.tar")
        self.assertEqual(resolves_to(self.tmp, True), "ckpt_00001.pth.tar")

    def test_new_best_releases_the_old_one(self):
        save(self.tmp, 1, is_best=True)
        save(self.tmp, 2)
        save(self.tmp, 3, is_best=True)
        save(self.tmp, 4)
        # 1 is no longer pinned, so it goes; 3 stays because it is now best.
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [3, 4])

    def test_save_last_one_still_keeps_best(self):
        save(self.tmp, 1, is_best=True, save_last=1)
        save(self.tmp, 2, save_last=1)
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [1, 2])

    def test_no_tmp_files_survive(self):
        save(self.tmp, 1)
        self.assertEqual(names(self.tmp), ["ckpt_00001.pth.tar"])

    def test_stale_tmp_is_swept(self):
        """A killed job leaves a partial .tmp; it must not be adopted or counted."""
        open(os.path.join(self.tmp, "ckpt_00009.pth.tar.tmp"), "w").close()
        save(self.tmp, 1)
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [1])
        self.assertEqual(names(self.tmp), ["ckpt_00001.pth.tar"])


class TestResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        save(self.tmp, 1, is_best=True, best_val_metric=54.66)
        save(self.tmp, 2, best_val_metric=54.66)

    def test_latest_best_and_explicit_epoch(self):
        cases = {"latest": 2, "best": 1, 1: 1, "1": 1}
        for arg, epoch in cases.items():
            path = ckpt.resolve_resume_target(self.tmp, False, arg)
            self.assertEqual(torch.load(path, weights_only=False)["epoch"], epoch, arg)

    def test_inference_ignores_resume_from(self):
        """best=True is the inference path and must always land on the pinned best."""
        path = ckpt.resolve_resume_target(self.tmp, True, "latest")
        self.assertEqual(torch.load(path, weights_only=False)["epoch"], 1)

    def test_missing_epoch_raises_and_names_the_alternatives(self):
        with self.assertRaises(FileNotFoundError) as cm:
            ckpt.resolve_resume_target(self.tmp, False, 99)
        self.assertIn("[1, 2]", str(cm.exception))

    def test_pinned_best_metric(self):
        self.assertEqual(ckpt.pinned_best_metric(self.tmp), 54.66)

    def test_pinned_best_metric_absent(self):
        self.assertEqual(ckpt.pinned_best_metric(tempfile.mkdtemp()), float("inf"))

    def test_pinned_best_metric_unrecorded(self):
        """A checkpoint predating the key: no bar to inherit, so start over."""
        d = tempfile.mkdtemp()
        save(d, 1, is_best=True)
        self.assertEqual(ckpt.pinned_best_metric(d), float("inf"))


class TestLegacyAdoption(unittest.TestCase):
    """Pre-scheme runs have two regular files; a symlink cannot replace one."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def write_legacy(self, latest_epoch, best_epoch):
        torch.save({"epoch": latest_epoch, "best_val_metric": 61.29},
                   ckpt.link_path(self.tmp, False))
        torch.save({"epoch": best_epoch, "best_val_metric": 54.66},
                   ckpt.link_path(self.tmp, True))

    def test_both_files_adopted(self):
        self.write_legacy(732, 722)
        save(self.tmp, 733, save_last=2)
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [722, 732, 733])
        self.assertEqual(resolves_to(self.tmp, True), "ckpt_00722.pth.tar")
        self.assertEqual(resolves_to(self.tmp, False), "ckpt_00733.pth.tar")

    def test_bar_comes_from_the_pinned_best_not_the_latest(self):
        """The epoch-722 regression: the latest file's number is not the bar."""
        self.write_legacy(732, 722)
        ckpt.adopt_legacy_checkpoints(self.tmp)
        self.assertEqual(ckpt.pinned_best_metric(self.tmp), 54.66)

    def test_same_epoch_in_both_files_dedupes(self):
        self.write_legacy(700, 700)
        ckpt.adopt_legacy_checkpoints(self.tmp)
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [700])
        self.assertEqual(resolves_to(self.tmp, True), "ckpt_00700.pth.tar")
        self.assertEqual(resolves_to(self.tmp, False), "ckpt_00700.pth.tar")

    def test_idempotent(self):
        self.write_legacy(732, 722)
        ckpt.adopt_legacy_checkpoints(self.tmp)
        ckpt.adopt_legacy_checkpoints(self.tmp)
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [722, 732])


class TestMetricsJournal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def rows(self):
        with open(os.path.join(self.tmp, ckpt.METRICS_FILE), newline="") as f:
            return list(csv.DictReader(f))

    def test_header_written_once(self):
        ckpt.append_metrics_row(self.tmp, {"epoch": 1, "val_loss": -1.0})
        ckpt.append_metrics_row(self.tmp, {"epoch": 2, "val_loss": -2.0})
        self.assertEqual([r["epoch"] for r in self.rows()], ["1", "2"])

    def test_values_follow_the_header_not_the_row_order(self):
        """The bug this guards: same keys, different dict order, silently misfiled."""
        ckpt.append_metrics_row(self.tmp, {"epoch": 1, "a": "A1", "b": "B1"})
        ckpt.append_metrics_row(self.tmp, {"b": "B2", "epoch": 2, "a": "A2"})
        self.assertEqual([(r["a"], r["b"]) for r in self.rows()],
                         [("A1", "B1"), ("A2", "B2")])

    def test_new_column_widens_and_backfills_blank(self):
        ckpt.append_metrics_row(self.tmp, {"epoch": 1, "a": "A1"})
        ckpt.append_metrics_row(self.tmp, {"epoch": 2, "a": "A2", "worst": "W2"})
        rows = self.rows()
        self.assertEqual(rows[0]["worst"], "")
        self.assertEqual(rows[1]["worst"], "W2")
        self.assertEqual(rows[0]["a"], "A1")

    def test_dropped_column_stays_blank(self):
        ckpt.append_metrics_row(self.tmp, {"epoch": 1, "rmse_min": "41.0"})
        ckpt.append_metrics_row(self.tmp, {"epoch": 2, "worst": "91.8"})
        rows = self.rows()
        self.assertEqual(rows[1]["rmse_min"], "")
        self.assertEqual(rows[0]["rmse_min"], "41.0")

    def test_read_metrics_takes_the_last_row_per_epoch(self):
        """Resuming from best replays epochs, so rows repeat and run backwards."""
        for epoch, loss in ((1, "-1"), (2, "-2"), (3, "-3"), (2, "-2b"), (3, "-3b")):
            ckpt.append_metrics_row(self.tmp, {"epoch": epoch, "val_loss": loss})
        got = ckpt.read_metrics(self.tmp)
        self.assertEqual([r["epoch"] for r in got], ["1", "2", "3"])
        self.assertEqual([r["val_loss"] for r in got], ["-1", "-2b", "-3b"])

    def test_torn_final_line_is_skipped(self):
        ckpt.append_metrics_row(self.tmp, {"epoch": 1, "val_loss": "-1"})
        with open(os.path.join(self.tmp, ckpt.METRICS_FILE), "a") as f:
            f.write("not-an-epoch")
        self.assertEqual([r["epoch"] for r in ckpt.read_metrics(self.tmp)], ["1"])

    def test_absent_journal_reads_empty(self):
        self.assertEqual(ckpt.read_metrics(self.tmp), [])

    def test_survives_a_checkpoint_being_pruned(self):
        """The journal is the record of what every epoch scored, not the files."""
        for e in (1, 2, 3, 4):
            save(self.tmp, e)
            ckpt.append_metrics_row(self.tmp, {"epoch": e, "val_loss": str(-e)})
        self.assertEqual(ckpt.list_checkpoints(self.tmp), [3, 4])
        self.assertEqual(len(ckpt.read_metrics(self.tmp)), 4)


if __name__ == "__main__":
    unittest.main()
