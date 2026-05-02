"""Build the dataset-level mask file (`masks.npz`) for a flood_transformer dataset.

The mask is a property of the underlying ``.npy`` files, not of any particular
training run, split, or model variant. One mask is computed per variable
present in ``inputdir`` and written to ``{inputdir}/masks.npz`` as a flat
archive keyed by variable name. Both training and inference read this file at
runtime and pick the rows they need; neither writes it.

Run once after the per-variable ``.npy`` files are (re)generated:

    python data/build_dataset_masks.py --inputdir /lcrc/.../conus_5km

The script discovers variables by globbing ``*.npy`` in ``inputdir``, skipping
the coordinate files (``date_*``, ``lat_*``, ``lon_*``). Variable role
(dynamic vs static) is detected from array ``ndim`` — 3D ``(T, H, W)`` collapses
along ``T`` with ``np.all(arr == 0, axis=0)``; 2D ``(H, W)`` is compared to
zero directly. Mask convention: ``True`` = valid (cell was nonzero somewhere).
"""

from __future__ import annotations

import argparse
import glob
import os
import timeit

import numpy as np


COORD_PREFIXES = ("date_", "lat_", "lon_")


def _variable_name_from_filename(filename: str) -> str:
    """``2m_temperature_24hr_2005-2024.npy`` -> ``2m_temperature``.

    Filenames follow ``{var}_{tag}_{file_label}.npy`` where ``tag`` and
    ``file_label`` contain no underscores in practice (e.g. ``24hr``,
    ``2005-2024``). Variable names may include underscores.
    """
    stem = os.path.basename(filename)
    if stem.endswith(".npy"):
        stem = stem[:-4]
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(
            f"Cannot parse variable name from {filename!r}; "
            "expected '{var}_{tag}_{file_label}.npy'."
        )
    return parts[0]


def _is_coord_file(filename: str) -> bool:
    base = os.path.basename(filename)
    return any(base.startswith(p) for p in COORD_PREFIXES)


def _compute_mask_for_array(path: str) -> np.ndarray:
    """Return a 2D bool mask (True = valid). Streams along T for 3D arrays."""
    arr = np.load(path, mmap_mode="r")
    if arr.ndim == 3:
        zero_mask = np.ones(arr.shape[1:], dtype=bool)
        chunk = max(1, arr.shape[0] // 32)
        for start in range(0, arr.shape[0], chunk):
            zero_mask &= np.all(arr[start : start + chunk] == 0, axis=0)
            if not zero_mask.any():
                break
        return np.invert(zero_mask)
    if arr.ndim == 2:
        return np.asarray(arr) != 0
    raise ValueError(
        f"Unsupported array ndim={arr.ndim} for {path!r}; expected 2 or 3."
    )


def build_masks(inputdir: str) -> str:
    """Compute per-variable masks for every ``.npy`` in ``inputdir``.

    Writes ``{inputdir}/masks.npz`` atomically (``.tmp`` then rename) and
    returns the output path.
    """
    npy_files = sorted(
        f for f in glob.glob(os.path.join(inputdir, "*.npy"))
        if not _is_coord_file(f)
    )
    if not npy_files:
        raise FileNotFoundError(f"No data .npy files found in {inputdir}")

    masks: dict = {}
    t0 = timeit.default_timer()
    for i, path in enumerate(npy_files, 1):
        var = _variable_name_from_filename(path)
        if var in masks:
            raise ValueError(
                f"Duplicate variable name {var!r} from {path!r}; "
                "two .npy files with the same variable but different "
                "tag/file_label exist in this inputdir."
            )
        mask = _compute_mask_for_array(path)
        masks[var] = mask
        print(f"  [{i}/{len(npy_files)}] {var}: nonzero cells = {int(mask.sum())} / {mask.size}")

    out_path = os.path.join(inputdir, "masks.npz")
    tmp_path = out_path + ".tmp"
    # np.savez auto-appends ".npz" to string paths. Pass an open file handle
    # so the literal tmp_path is used and the rename below is atomic.
    with open(tmp_path, "wb") as fh:
        np.savez(fh, **masks)
    os.replace(tmp_path, out_path)
    elapsed = timeit.default_timer() - t0
    print(
        f"Wrote {out_path} in {elapsed:.1f}s — {len(masks)} variables: "
        f"{sorted(masks.keys())}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputdir",
        required=True,
        help="Directory containing per-variable {var}_{tag}_{file_label}.npy files.",
    )
    args = parser.parse_args()
    build_masks(args.inputdir)


if __name__ == "__main__":
    main()
