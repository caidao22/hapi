"""Disk I/O for the input data bundle used by training and inference.

This module owns the boilerplate that ``train.py`` and ``inference.py`` used
to duplicate: loading per-variable ``.npy`` files (with optional mmap copy
to local scratch), building the boolean mask, and reading the date / lat /
lon coordinate arrays.

The single entry point is :func:`load_input_data`, which returns an
:class:`InputBundle` carrying every array the downstream dataloader builders
need. Slicing into train / val / test ranges is the responsibility of the
dataloader builders, not this module — the bundle covers whatever range was
loaded (controlled by the function's ``date_range`` argument).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import timeit
import warnings
from dataclasses import dataclass
from typing import List, Tuple, Union

import numpy as np

from distributed import all_reduce_scalar, barrier, ismain, islocalmain


@dataclass
class InputBundle:
    """Container for everything loaded from disk for a given time slice.

    Attributes:
        data_array: Either a ``list`` of mmap'd arrays (one per dynamic var,
            each shaped ``(T, H, W)``) when ``mmapdir`` is configured, or a
            single ``np.ndarray`` of shape ``(C, T, H, W)`` otherwise. This
            matches what the dataloader builders accept directly.
        static_fields: List of 2D ``(H, W)`` arrays, one per static variable.
            Empty list when there are no static variables.
        masks: Boolean array of shape ``(num_total, H, W)`` — ``True`` where
            the cell is valid (non-zero data). Channel order is
            prognostic + forcing + static.
        dates: 1D array of ``np.datetime64`` for the loaded slice.
        lat, lon: 1D coordinate arrays.
        variables: Variable names in load order (prognostic + forcing + static).
        grid_size: ``(H, W)``.
    """

    data_array: Union[List[np.ndarray], np.ndarray]
    static_fields: List[np.ndarray]
    masks: np.ndarray
    dates: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    variables: List[str]
    grid_size: Tuple[int, int]


def _resolve_index_range(
    *,
    date_range: Tuple,
    dates: np.ndarray,
) -> Tuple[int, int]:
    """Translate a date range into ``(start_idx, end_idx)``.

    Both endpoints of ``date_range=(start, end)`` are inclusive (matches
    WeatherBench convention) and resolved via ``np.searchsorted``.
    """
    start = np.datetime64(str(date_range[0]))
    end = np.datetime64(str(date_range[1]))
    if start < dates[0] or end > dates[-1]:
        warnings.warn(
            f"date_range ({date_range[0]}, {date_range[1]}) extends outside "
            f"available dates ({dates[0]} .. {dates[-1]}); clipping to available data.",
            RuntimeWarning,
            stacklevel=2,
        )
    start_idx = int(np.searchsorted(dates, start, side="left"))
    end_idx = int(np.searchsorted(dates, end, side="right"))
    if start_idx >= end_idx:
        raise ValueError(
            f"date_range ({date_range[0]}, {date_range[1]}) yields empty slice "
            f"in dates spanning {dates[0]} .. {dates[-1]}."
        )
    return start_idx, end_idx


def _file_for(inputdir: str, var: str, tag: str, file_label: str) -> str:
    return f"{inputdir}/{var}_{tag}_{file_label}.npy"


def _source_key(inputdir: str) -> str:
    """Stable short key identifying a dataset directory.

    Includes the basename so scratch stays greppable by a human, plus a hash
    of the resolved path so two directories with the same basename cannot
    collide.
    """
    real = os.path.realpath(inputdir)
    digest = hashlib.sha1(real.encode()).hexdigest()[:10]
    return f"{os.path.basename(real.rstrip('/'))}-{digest}"


def _needs_copy(src_file: str, dst_file: str) -> bool:
    """True when the scratch copy is missing or does not match its source.

    ``shutil.copy2`` preserves mtime to nanosecond precision, so an exact
    ``mtime_ns`` comparison identifies the copy. The previous ``dst_mtime <
    src_mtime`` ordering test was the bug: a copy taken from a *newer* file
    looks fresh under it. Equality also catches a source re-preprocessed to
    the same byte size, which the size check alone misses.
    """
    if not os.path.exists(dst_file):
        return True
    src = os.stat(src_file)
    dst = os.stat(dst_file)
    return dst.st_size != src.st_size or dst.st_mtime_ns != src.st_mtime_ns


def load_input_data(
    config: dict,
    *,
    date_range: Tuple,
    device=None,
    verbose: bool = True,
    allow_scratch_copy: bool = True,
) -> InputBundle:
    """Load every input array referenced by ``config`` for a calendar date slice.

    Parameters
    ----------
    config:
        Same dict used by the rest of the codebase; the relevant keys are
        ``inputdir``, ``mmapdir`` (optional), ``step_interval_tag``,
        ``file_label`` (the on-disk filename suffix, e.g. ``"2005-2024"``),
        and ``in_variables`` / ``num_static`` / ``num_forcing``.
    date_range:
        ``("YYYY-MM-DD", "YYYY-MM-DD")`` inclusive on both endpoints.
        Resolved against the on-disk ``date_*.npy`` array via
        ``np.searchsorted``.
    device:
        Used only for the distributed ``all_reduce_scalar`` / ``barrier``
        calls in the mmap branch. Pass ``self.device`` from the caller.
    allow_scratch_copy:
        When True (default) and ``mmapdir`` is configured, the local-main rank
        copies the full per-variable ``.npy`` files to local scratch once and
        every rank mmaps from there. That amortizes across training's many
        epochs over nearly all years. Set False to skip the copy and read the
        requested slice directly from ``inputdir`` via mmap — inference does
        this because a single pass over a short ``date_range`` (e.g. one test
        year) must not copy the entire multi-year archive (~170 GB) to scratch.

    The mask file ``{inputdir}/masks.npz`` is required and never written here.
    Build it once with ``data/build_dataset_masks.py`` after the per-variable
    ``.npy`` files are (re)generated.
    """

    inputdir = config["inputdir"]
    tag = config["step_interval_tag"]
    file_label = config["file_label"]
    load_variables = list(config["in_variables"])
    num_static = int(config.get("num_static", 0))
    num_dynamic = len(load_variables) - num_static
    dynamic_variables = load_variables[:num_dynamic]
    static_variables = load_variables[num_dynamic:]

    # 1. Load dates first so we can compute index bounds without touching
    #    any of the heavy arrays.
    dates_full = np.load(_file_for(inputdir, "date", tag, file_label))

    # 2. Read the shape of the first dynamic variable to learn (T, H, W).
    fv = np.load(
        _file_for(inputdir, dynamic_variables[0], tag, file_label), mmap_mode="r"
    )
    fvshape = list(fv.shape)
    grid_size = (fvshape[-2], fvshape[-1])

    start_idx, end_idx = _resolve_index_range(
        date_range=date_range, dates=dates_full
    )
    fvshape[0] = end_idx - start_idx
    dates = dates_full[start_idx:end_idx]
    lat = np.load(_file_for(inputdir, "lat", tag, file_label))
    lon = np.load(_file_for(inputdir, "lon", tag, file_label))

    # 3. Load static fields. Small — load eagerly, support legacy 3D format.
    static_fields: List[np.ndarray] = []
    for var in static_variables:
        sf = np.load(_file_for(inputdir, var, tag, file_label), mmap_mode="r")
        if sf.ndim == 3:
            sf = sf[0]
        static_fields.append(np.asarray(sf))

    # 4. Load dynamic variables. Preserve the existing mmap semantics: when
    #    mmapdir is set (and the scratch copy is allowed), only the local-main
    #    rank copies missing or size-mismatched files, all ranks barrier, then
    #    everyone mmaps from the local copy. Otherwise (no mmapdir, or the
    #    caller opted out via allow_scratch_copy=False) read only the requested
    #    slice from inputdir directly — inference does this so a short test
    #    range does not trigger a full multi-year copy to scratch.
    if allow_scratch_copy and config.get("mmapdir") and os.path.isdir(config["mmapdir"]):
        if ismain() and verbose:
            tr_start = timeit.default_timer()
        # Namespace the scratch copy by source directory. Without this every
        # dataset sharing a {var}_{tag}_{file_label} naming scheme collides on
        # one path, so a copy made from one dataset silently shadows another
        # (5km vs conus_5km produce byte-identical shapes and sizes).
        mmapdir = os.path.join(config["mmapdir"], _source_key(inputdir))
        if islocalmain():
            os.makedirs(mmapdir, exist_ok=True)
            for var in dynamic_variables:
                src_file = _file_for(inputdir, var, tag, file_label)
                dst_file = _file_for(mmapdir, var, tag, file_label)
                if _needs_copy(src_file, dst_file):
                    shutil.copy2(src_file, dst_file)
        # all_reduce as a workaround — barrier() alone is unreliable here.
        all_reduce_scalar(0, device)
        barrier(device)
        if ismain() and verbose:
            elapsed = timeit.default_timer() - tr_start
            print(
                f"Prepraring memory-mapped data files takes {elapsed:.3f}s. "
                f"This may be slow if the files do not exist in {mmapdir}."
            )
        data_array: Union[List[np.ndarray], np.ndarray] = []
        for var in dynamic_variables:
            onevar = np.load(
                _file_for(mmapdir, var, tag, file_label), mmap_mode="r"
            )
            data_array.append(onevar[start_idx:end_idx])
    else:
        data_array = np.empty([num_dynamic, *fvshape], dtype=np.float32)
        for k, var in enumerate(dynamic_variables):
            fv = np.load(
                _file_for(inputdir, var, tag, file_label), mmap_mode="r"
            )
            data_array[k, :] = fv[start_idx:end_idx]

    # 5. Load masks. Read-only at runtime — built offline by
    #    data/build_dataset_masks.py so the mask reflects the full dataset
    #    rather than whatever date_range happens to be in flight. The file
    #    stores one 2D mask per variable name; we pick the rows we need and
    #    stack in load order.
    if ismain() and verbose:
        tr_start = timeit.default_timer()
    masks_path = f"{inputdir}/masks.npz"
    if not os.path.exists(masks_path):
        raise FileNotFoundError(
            f"Mask file {masks_path} is missing. Build it with:\n"
            f"  python data/build_dataset_masks.py --inputdir {inputdir}"
        )
    with np.load(masks_path) as masks_data:
        available = set(masks_data.files)
        missing = [v for v in load_variables if v not in available]
        if missing:
            raise ValueError(
                f"Mask file {masks_path} is missing variables: {missing}\n"
                f"  available: {sorted(available)}\n"
                f"  requested: {list(load_variables)}\n"
                f"Rebuild with: python data/build_dataset_masks.py --inputdir {inputdir}"
            )
        masks = np.stack([masks_data[v] for v in load_variables], axis=0)
    if ismain() and verbose:
        elapsed = timeit.default_timer() - tr_start
        print(f"Loading physical masks takes {elapsed:.3f}s.")

    return InputBundle(
        data_array=data_array,
        static_fields=static_fields,
        masks=masks,
        dates=dates,
        lat=lat,
        lon=lon,
        variables=load_variables,
        grid_size=grid_size,
    )
