"""Unit tests for the resume-path variable-schema guard.

``_check_resume_schema`` is a pure comparison between a checkpoint's recorded
schema and the config's, so these run without a trainer, a model, or a GPU.
It exists for the case shapes cannot catch: two same-role variables swapped
loads clean under ``strict=True`` and silently binds every channel, output head
and log-variance to the wrong variable.
"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train  # noqa: E402

PROGNOSTIC = ["river_discharge", "runoff_water_equivalent"]
FORCING = ["total_precipitation"]
STATIC = ["dem"]


def config(prognostic=PROGNOSTIC, forcing=FORCING, static=STATIC):
    names = list(prognostic) + list(forcing) + list(static)
    return {
        "in_variables": names,
        "num_prognostic": len(prognostic),
        "num_forcing": len(forcing),
        "num_static": len(static),
        "variables": [{"name": n} for n in names],
    }


def state(cfg):
    """The schema fields `save_checkpoint` records, as `restore` reads them."""
    return dict(train._schema_metadata(cfg))


def check(st, cfg):
    with redirect_stdout(io.StringIO()) as out:
        train._check_resume_schema(st, cfg, "ckpt_00012.pth.tar")
    return out.getvalue()


class TestResumeSchemaGuard(unittest.TestCase):
    def test_same_schema_passes(self):
        cfg = config()
        self.assertEqual(check(state(cfg), cfg), "")

    def test_same_role_swap_raises(self):
        """The silent case: same shapes, permuted channels."""
        old = state(config(prognostic=PROGNOSTIC[::-1]))
        with self.assertRaises(ValueError) as e:
            check(old, config())
        self.assertIn("different variable schema", str(e.exception))
        self.assertIn("river_discharge", str(e.exception))

    def test_rename_raises(self):
        old = state(config(prognostic=["river_discharge", "runoff_we"]))
        with self.assertRaises(ValueError):
            check(old, config())

    def test_role_count_change_raises(self):
        old = state(config(prognostic=PROGNOSTIC[:1], forcing=PROGNOSTIC[1:] + FORCING))
        with self.assertRaises(ValueError) as e:
            check(old, config())
        self.assertIn("num_prognostic: 1 -> 2", str(e.exception))

    def test_missing_metadata_says_so_and_passes(self):
        """No metadata is 'cannot verify', not 'verified equal'."""
        msg = check({"epoch": 12}, config())
        self.assertIn("predates schema metadata", msg)
