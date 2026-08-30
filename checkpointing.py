#!/usr/bin/env python3
"""Checkpoint files on disk, and the per-epoch metrics journal.

Layout of a run directory::

    ckpt_00722.pth.tar          one real file per retained epoch
    ckpt_00732.pth.tar
    checkpoint.pth.tar   ->     symlink, latest retained
    model_best.pth.tar   ->     symlink, best retained (pinned against rotation)
    metrics.csv                 append-only journal

Filesystem work only -- loading a checkpoint into a model stays in
``train.trainer.restore_checkpoint``.
"""

import csv
import os
import time

import torch

from distributed import ismain

CKPT_PREFIX = "ckpt_"
CKPT_SUFFIX = ".pth.tar"
LATEST_LINK = "checkpoint.pth.tar"
BEST_LINK = "model_best.pth.tar"
METRICS_FILE = "metrics.csv"


# --------------------------------------------------------------------------- #
# naming
# --------------------------------------------------------------------------- #

def ckpt_name(epoch):
    """Filename holding ``epoch``."""
    return "%s%05d%s" % (CKPT_PREFIX, epoch, CKPT_SUFFIX)


def ckpt_epoch(name):
    """Epoch encoded in a ``ckpt_<epoch>.pth.tar`` name, or None if it is not one."""
    if not (name.startswith(CKPT_PREFIX) and name.endswith(CKPT_SUFFIX)):
        return None
    mid = name[len(CKPT_PREFIX) : -len(CKPT_SUFFIX)]
    return int(mid) if mid.isdigit() else None


def list_checkpoints(dirpath):
    """Retained epochs, ascending. Only committed files are visible."""
    if not os.path.isdir(dirpath):
        return []
    found = [ckpt_epoch(n) for n in os.listdir(dirpath)]
    return sorted(e for e in found if e is not None)


def link_path(dirpath, best):
    """Path of the ``model_best`` (``best=True``) or ``checkpoint`` symlink."""
    return os.path.join(dirpath, BEST_LINK if best else LATEST_LINK)


def point_link(dirpath, best, target):
    """Repoint a symlink atomically -- a reader sees the old target or the new."""
    link = link_path(dirpath, best)
    tmp = link + ".tmp"
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(target, tmp)
    os.replace(tmp, link)


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #

def save_checkpoint(dirpath, state, is_best, save_last=2):
    """Write ``state`` as its epoch's file, repoint the symlinks, prune.

    Returns what the directory holds afterwards: ``target`` (the file written),
    ``best`` (what ``model_best`` resolves to), ``kept`` (retained epochs).
    """
    adopt_legacy_checkpoints(dirpath)
    target = ckpt_name(state["epoch"])
    modelfile = os.path.join(dirpath, target)
    # Temp then rename, so visible implies complete: a truncated file would be
    # picked by resume and counted toward save_last, evicting a good one.
    tmpfile = modelfile + ".tmp"
    with open(tmpfile, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(5):
        try:
            os.rename(tmpfile, modelfile)
            break
        except OSError:
            if attempt < 4:
                time.sleep(1)
            else:
                raise
    point_link(dirpath, False, target)
    if is_best:
        point_link(dirpath, True, target)
    prune_checkpoints(dirpath, save_last)
    best_link = link_path(dirpath, True)
    best = (os.path.basename(os.readlink(best_link))
            if os.path.islink(best_link) else None)
    return {"target": target, "best": best, "kept": list_checkpoints(dirpath)}


def prune_checkpoints(dirpath, save_last=2):
    """Keep the newest ``save_last`` epochs plus whatever the symlinks resolve to."""
    save_last = max(1, int(save_last))
    epochs = list_checkpoints(dirpath)
    keep = set(epochs[-save_last:])
    for best in (False, True):
        link = link_path(dirpath, best)
        if os.path.islink(link):
            epoch = ckpt_epoch(os.path.basename(os.readlink(link)))
            if epoch is not None:
                keep.add(epoch)
    for epoch in epochs:
        if epoch not in keep:
            os.remove(os.path.join(dirpath, ckpt_name(epoch)))
    for name in os.listdir(dirpath):  # sweep temps left behind by a killed job
        if name.endswith(".tmp") and name.startswith(CKPT_PREFIX):
            os.remove(os.path.join(dirpath, name))


def adopt_legacy_checkpoints(dirpath):
    """Fold pre-existing regular checkpoint files into the numbered scheme.

    A symlink cannot be created over a regular file, so the legacy names are
    renamed to their numbered form first. No-op once adopted.
    """
    for best in (False, True):
        link = link_path(dirpath, best)
        if not os.path.isfile(link) or os.path.islink(link):
            continue
        epoch = torch.load(link, map_location="cpu", weights_only=False)["epoch"]
        target = ckpt_name(epoch)
        dest = os.path.join(dirpath, target)
        if os.path.exists(dest):
            os.remove(link)  # the other name already adopted this epoch
        else:
            os.rename(link, dest)
        point_link(dirpath, best, target)
        if ismain():
            print("Adopted legacy %s as %s" % (os.path.basename(link), target))


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #

def checkpoint_exists(dirpath, best):
    return os.path.exists(link_path(dirpath, best)) or bool(list_checkpoints(dirpath))


def resolve_resume_target(dirpath, best, resume_from="latest"):
    """Path of the checkpoint to load.

    ``resume_from`` chooses among retained epochs: ``"latest"``, ``"best"``, or
    an epoch number.  ``best=True`` (inference) always means the pinned best and
    ignores it.
    """
    if not best:
        if isinstance(resume_from, int) or str(resume_from).isdigit():
            epoch = int(resume_from)
            path = os.path.join(dirpath, ckpt_name(epoch))
            if not os.path.exists(path):
                raise FileNotFoundError(
                    "resume_from: %d, but %s does not exist. Retained: %s"
                    % (epoch, path, list_checkpoints(dirpath))
                )
            return path
        best = str(resume_from) == "best"
    return link_path(dirpath, best)


def pinned_best_metric(dirpath):
    """``best_val_metric`` recorded in model_best, or inf if unreadable."""
    best = link_path(dirpath, True)
    if not os.path.exists(best):
        return float("inf")
    try:
        return torch.load(best, map_location="cpu", weights_only=False)[
            "best_val_metric"
        ]
    except Exception:
        return float("inf")


# --------------------------------------------------------------------------- #
# metrics journal
# --------------------------------------------------------------------------- #

def append_metrics_row(dirpath, row):
    """Append one epoch to ``metrics.csv``.

    A journal, not a table: resuming from the best checkpoint replays epochs, so
    rows can repeat and run backwards. The ``job`` column separates chain segments.
    """
    path = os.path.join(dirpath, METRICS_FILE)
    header = None
    if os.path.exists(path):
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
    if header is None:
        header = list(row)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)
    elif set(row) - set(header):
        header = _widen_header(path, header, row)
    # Positional against the header on disk, not this row's key order: a run
    # whose columns changed would file values under the wrong names.
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([row.get(k, "") for k in header])


def _widen_header(path, header, row):
    """Rewrite the journal under ``header`` plus whatever ``row`` adds.

    Columns come and go as the metrics do. Old rows keep their values and get
    blanks for the new columns; dropped columns stay, blank from here on.
    """
    wider = header + [k for k in row if k not in header]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(wider)
        for old_row in rows:
            writer.writerow([old_row.get(k) or "" for k in wider])
    os.replace(tmp, path)
    return wider


def read_metrics(dirpath):
    """The journal as a list of dicts, last row per epoch, ascending.

    The later row wins: a resume re-runs epochs already in the file.
    """
    path = os.path.join(dirpath, METRICS_FILE)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    by_epoch = {}
    for r in rows:
        try:
            by_epoch[int(r["epoch"])] = r
        except (KeyError, TypeError, ValueError):
            continue  # a torn final line from a killed job
    return [by_epoch[e] for e in sorted(by_epoch)]
