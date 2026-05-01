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

import os
import shutil
import timeit
import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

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


def _cache_variables_match(path: str, variables: Sequence[str], key: str = "variables") -> bool:
    if not os.path.exists(path):
        return False
    with np.load(path, allow_pickle=True) as cache:
        if key not in cache.files:
            return False
        cached_variables = list(cache[key])
    return cached_variables == list(variables)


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


def load_input_data(
    config: dict,
    *,
    date_range: Tuple,
    device=None,
    cache_masks: bool = True,
    verbose: bool = True,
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
    cache_masks:
        If True (default), read/write ``{inputdir}/masks.npz`` keyed on the
        variable list.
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
    #    mmapdir is set, only the local-main rank copies missing or
    #    size-mismatched files, all ranks barrier, then everyone mmaps from
    #    the local copy. Otherwise read from inputdir directly.
    if config.get("mmapdir") and os.path.isdir(config["mmapdir"]):
        if ismain() and verbose:
            tr_start = timeit.default_timer()
        mmapdir = config["mmapdir"]
        if islocalmain():
            for var in dynamic_variables:
                src_file = _file_for(inputdir, var, tag, file_label)
                dst_file = _file_for(mmapdir, var, tag, file_label)
                if not os.path.exists(dst_file):
                    shutil.copy(src_file, dst_file)
                else:
                    src_size = os.path.getsize(src_file)
                    dst_size = os.path.getsize(dst_file)
                    if dst_size != src_size:
                        shutil.copy(src_file, dst_file)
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

    # 5. Build masks. Cache hit avoids the per-channel zero-scan.
    if ismain() and verbose:
        tr_start = timeit.default_timer()
    masks_path = f"{inputdir}/masks.npz"
    legacy_masks_path = f"{inputdir}/masks.npy"
    if cache_masks:
        if os.path.exists(masks_path) and not _cache_variables_match(
            masks_path, load_variables
        ):
            os.remove(masks_path)
        if os.path.exists(legacy_masks_path) and not os.path.exists(masks_path):
            os.remove(legacy_masks_path)
    if cache_masks and os.path.exists(masks_path):
        with np.load(masks_path, allow_pickle=True) as masks_data:
            masks = masks_data["masks"]
    else:
        masks = np.empty(
            [len(load_variables), grid_size[0], grid_size[1]], dtype=bool
        )
        for k in range(num_dynamic):
            masks[k] = np.all(data_array[k][:] == 0, axis=0)
        for k, sf in enumerate(static_fields):
            masks[num_dynamic + k] = sf == 0
        masks = np.invert(masks)
        if cache_masks and ismain():
            np.savez(
                masks_path,
                variables=np.array(load_variables, dtype=object),
                masks=masks,
            )
    if ismain() and verbose:
        elapsed = timeit.default_timer() - tr_start
        print(f"Computing physical masks takes {elapsed:.3f}s.")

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
