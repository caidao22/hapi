"""Dataloaders for ERA5-like gridded data.

Two builders, separate concerns:

- :func:`get_train_val_dataloaders` slices a single :class:`InputBundle` (or
  raw arrays) into calendar-disjoint train and val DataLoaders, and computes
  per-variable normalization stats once over the train slice. Stats are
  cached at ``stats_path`` keyed on the variable list.

- :func:`get_test_dataloader` builds a single test/predict DataLoader. It is
  **fail-fast on the stats cache**: when ``stats_path`` is set, the cache
  must already exist with a matching ``variables`` list, or the call raises.
  Pass ``stats_path=None`` to opt into recompute on the test slice (debug
  only — those stats are out-of-distribution relative to training).

Throughout this module, ``...`` in shape annotations denotes one or more
spatial dimensions, e.g. ``(H, W)`` for 2-D grids or ``(H, W, D)`` for 3-D.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import numpy as np
from distributed import ismain, all_reduce_list
import os.path


def _stats_cache_matches(stats_path, variables):
    if stats_path is None or not os.path.exists(stats_path):
        return False
    with np.load(stats_path, allow_pickle=True) as stats:
        if "variables" not in stats.files:
            return False
        cached_variables = list(stats["variables"])
    return cached_variables == list(variables)


def _require_valid_stats_cache(stats_path, expect_variables):
    """Inference precondition: stats file exists with a matching variables list.

    Raises ``FileNotFoundError`` if the file is missing and ``ValueError`` if
    the cached variables don't match. Inference must not silently recompute on
    the test slice — that produces normalization stats from out-of-distribution
    data and overwrites the training cache.
    """
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Stats cache {stats_path} is required for inference. "
            "Re-run training to regenerate, or pass stats_path=None to "
            "recompute on the test slice."
        )
    with np.load(stats_path, allow_pickle=True) as cache:
        if "variables" not in cache.files:
            raise ValueError(
                f"Stats cache {stats_path} has no 'variables' field; "
                "delete it and re-run training to regenerate."
            )
        cached = list(cache["variables"])
    if cached != list(expect_variables):
        raise ValueError(
            f"Stats cache variables mismatch in {stats_path}.\n"
            f"  expected: {list(expect_variables)}\n"
            f"  cached:   {cached}\n"
            "Re-run training with the current variable schema to regenerate."
        )


def _normalize_data_array(data_array):
    """Return ``(data_array, num_dynamic)`` with single-array form transposed to ``(T, C, ...)``.

    ``num_dynamic`` is read from the *original* channel axis so the count is
    independent of the axis swap that follows — callers never have to worry
    about call ordering relative to the transpose.
    """
    if isinstance(data_array, (list, tuple)):
        return data_array, len(data_array)
    num_dynamic = data_array.shape[0]
    return np.ascontiguousarray(np.swapaxes(data_array, 0, 1)), num_dynamic


def _prepare_inputs(data_array, num_prognostic, num_forcing, static_fields, custom_norm):
    """Shared prologue for both builders: transpose, count channels, validate, default custom_norm."""
    custom_norm = custom_norm or []
    data_array, num_dynamic = _normalize_data_array(data_array)
    assert num_dynamic == num_prognostic + num_forcing, (
        f"data_array has {num_dynamic} dynamic channels but config says "
        f"num_prognostic + num_forcing = {num_prognostic + num_forcing}"
    )
    num_total = num_dynamic + (len(static_fields) if static_fields else 0)
    return data_array, num_total, custom_norm


def _slice_data_array(data_array, start, end):
    """Slice along the time axis (axis 0 in both single-array and list-of-arrays form)."""
    if isinstance(data_array, (list, tuple)):
        return [da[start:end] for da in data_array]
    return data_array[start:end]


def _build_dataset(
    data_array,
    start,
    end,
    *,
    dates,
    num_prognostic,
    num_forcing,
    static_fields,
    custom_norm,
    dt,
    history_size,
    future_size,
):
    """Build a single ``ERA5Dataset`` / ``MultiERA5Dataset`` over the time slice ``[start, end)``."""
    sliced = _slice_data_array(data_array, start, end)
    sliced_dates = dates[start:end] if dates is not None else None
    cls = MultiERA5Dataset if isinstance(data_array, (list, tuple)) else ERA5Dataset
    return cls(
        sliced,
        torch.get_default_dtype(),
        num_prognostic=num_prognostic,
        num_forcing=num_forcing,
        static_fields=static_fields,
        custom_norm=custom_norm,
        dt=dt,
        history_size=history_size,
        future_size=future_size,
        dates=sliced_dates,
    )


def _wrap(
    dataset,
    *,
    batch_size,
    shuffle,
    distributed,
    num_workers,
    persistent_workers,
):
    """Wrap a dataset in a DataLoader (with ``DistributedSampler`` if distributed)."""
    if distributed:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        dl_shuffle = False
    else:
        sampler = None
        dl_shuffle = shuffle
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=dl_shuffle,
        sampler=sampler,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        prefetch_factor=1 if num_workers > 0 else None,
        persistent_workers=persistent_workers and num_workers > 0,
    )


def _attach_stats(
    datasets,
    *,
    variables,
    stats_dataloader,
    num_total,
    custom_norm,
    stats_path,
    distributed,
    device,
    masks,
):
    """Compute or load normalization stats and apply them to every dataset in ``datasets``.

    ``variables`` is the cache key — written into the stats file on cache miss
    and matched against on cache hit. ``stats_dataloader`` is iterated only on
    cache miss. Callers that must not silently recompute (inference) should
    validate the cache up-front via ``_require_valid_stats_cache``.
    """
    datasets = tuple(datasets)
    if stats_path is not None and _stats_cache_matches(stats_path, variables):
        with np.load(stats_path) as stats:
            means = torch.from_numpy(stats["means"])
            stds = torch.from_numpy(stats["stds"])
            mins = torch.from_numpy(stats["mins"])
            maxs = torch.from_numpy(stats["maxs"])
            nzmins = torch.from_numpy(stats["nzmins"])
    else:
        means, stds, mins, maxs, nzmins = compute_dataloader_stats(
            stats_dataloader,
            num_total,
            distributed=distributed,
            device=device,
            masks=masks,
        )
        if ismain() and stats_path is not None:
            if not variables:
                raise ValueError(
                    f"Refusing to write stats cache to {stats_path} with an "
                    "empty variables list — the cache key would be unusable. "
                    "Pass variables= when building the dataloader."
                )
            np.savez(
                stats_path,
                variables=np.array(variables, dtype=object),
                means=means,
                stds=stds,
                mins=mins,
                maxs=maxs,
                nzmins=nzmins,
            )

    # Centers/scales default to (mean, std). For "minmax" we override to
    # (min, max-min); for "na" we use (0, 1) so normalization is a no-op.
    # "log1p" is not handled here — ERA5Dataset._custom_normalize applies
    # torch.log1p directly and ignores centers/scales for that channel.
    centers = means.clone()
    scales = stds.clone()
    if custom_norm:
        for i in range(num_total):
            if custom_norm[i] == "minmax":
                centers[i] = mins[i]
                scales[i] = maxs[i] - mins[i]
            elif custom_norm[i] == "na":
                centers[i] = 0
                scales[i] = 1
    for ds in datasets:
        ds.set_centers_scales(centers, scales)
        ds.set_nonzeromins(nzmins)


def _resolve_split_indices(dates, date_range, label):
    """Return ``(start, end)`` bundle indices for a date range.

    Inclusive on both endpoints. The trainer always loads the union
    ``train_range ∪ val_range``, so the out-of-window check below only fires
    for direct callers (tests, ad-hoc scripts) that build a smaller bundle.
    """
    if dates is None:
        raise ValueError(
            f"{label} requires a dates array on the bundle / builder."
        )
    start = np.datetime64(str(date_range[0]))
    end = np.datetime64(str(date_range[1]))
    if start < dates[0] or end > dates[-1]:
        raise ValueError(
            f"{label} ({date_range[0]} .. {date_range[1]}) falls outside the "
            f"loaded date window ({dates[0]} .. {dates[-1]})."
        )
    start_idx = int(np.searchsorted(dates, start, side="left"))
    end_idx = int(np.searchsorted(dates, end, side="right"))
    return start_idx, end_idx


def get_train_val_dataloaders(
    batch_size,
    data_array,
    *,
    num_prognostic,
    train_range,
    val_range=None,
    num_forcing=0,
    static_fields=None,
    custom_norm=None,
    history_size=2,
    distributed=None,
    device=None,
    steps=1,
    dt=1,
    dates=None,
    masks=None,
    stats_path=None,
    num_workers=2,
    persistent_workers=True,
    variables=None,
):
    """Build train + val dataloaders by slicing ``data_array`` on calendar dates.

    ``train_range`` and ``val_range`` are ``("YYYY-MM-DD", "YYYY-MM-DD")``
    pairs, both endpoints inclusive (WeatherBench convention). Both ranges
    must lie within the bundle's loaded ``dates`` window. Returns
    ``(train_dataloader, val_dataloader)``; ``val_dataloader`` is ``None``
    when ``val_range`` is omitted.
    """
    data_array, num_total, custom_norm = _prepare_inputs(
        data_array, num_prognostic, num_forcing, static_fields, custom_norm
    )

    train_start, train_end_idx = _resolve_split_indices(
        dates, train_range, "train_range"
    )
    if val_range is not None:
        val_start, val_end_idx = _resolve_split_indices(
            dates, val_range, "val_range"
        )
    else:
        val_start = val_end_idx = None

    common_kw = dict(
        dates=dates,
        num_prognostic=num_prognostic,
        num_forcing=num_forcing,
        static_fields=static_fields,
        custom_norm=custom_norm,
        dt=dt,
        history_size=history_size,
        future_size=steps,
    )
    train_ds = _build_dataset(data_array, train_start, train_end_idx, **common_kw)
    val_ds = (
        _build_dataset(data_array, val_start, val_end_idx, **common_kw)
        if val_start is not None
        else None
    )

    train_dataloader = _wrap(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        distributed=distributed,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
    )
    val_dataloader = (
        _wrap(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            distributed=distributed,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
        )
        if val_ds is not None
        else None
    )

    datasets = (train_ds,) if val_ds is None else (train_ds, val_ds)
    _attach_stats(
        datasets,
        variables=variables or [],
        stats_dataloader=train_dataloader,
        num_total=num_total,
        custom_norm=custom_norm,
        stats_path=stats_path,
        distributed=distributed,
        device=device,
        masks=masks,
    )
    return train_dataloader, val_dataloader


def get_test_dataloader(
    batch_size,
    data_array,
    *,
    num_prognostic,
    num_forcing=0,
    static_fields=None,
    custom_norm=None,
    history_size=2,
    distributed=None,
    device=None,
    steps=1,
    dt=1,
    dates=None,
    masks=None,
    stats_path=None,
    num_workers=0,
    persistent_workers=False,
    variables=None,
):
    """Build a single test/predict dataloader covering the entire ``data_array``.

    Stats handling is fail-fast: the cache at ``stats_path`` must exist and its
    ``variables`` must match the requested ``variables``. Pass
    ``stats_path=None`` to recompute on the test slice without saving — the
    only escape hatch (and one that should be used sparingly, since stats
    computed on a held-out test slice are not the stats the model was trained
    against).
    """
    if stats_path is not None:
        if not variables:
            raise ValueError(
                "get_test_dataloader requires variables= when stats_path is set "
                "so the cache contract can be checked."
            )
        _require_valid_stats_cache(stats_path, variables)
    data_array, num_total, custom_norm = _prepare_inputs(
        data_array, num_prognostic, num_forcing, static_fields, custom_norm
    )

    test_ds = _build_dataset(
        data_array,
        0,
        None,
        dates=dates,
        num_prognostic=num_prognostic,
        num_forcing=num_forcing,
        static_fields=static_fields,
        custom_norm=custom_norm,
        dt=dt,
        history_size=history_size,
        future_size=steps,
    )
    test_dataloader = _wrap(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        distributed=distributed,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
    )
    _attach_stats(
        (test_ds,),
        variables=variables or [],
        stats_dataloader=test_dataloader,
        num_total=num_total,
        custom_norm=custom_norm,
        stats_path=stats_path,
        distributed=distributed,
        device=device,
        masks=masks,
    )
    return test_dataloader


def compute_dataloader_stats(
    dloader, num_channels, distributed=None, device=None, masks=None
):
    means = torch.zeros(num_channels)
    mins = torch.full((num_channels,), torch.finfo(means.dtype).max)
    maxs = torch.full((num_channels,), torch.finfo(means.dtype).min)
    nzmins = torch.full((num_channels,), torch.finfo(means.dtype).max)
    if masks is not None:
        nzs = masks.sum((1, 2))
    flattened_mask = masks.view(masks.shape[0], -1) if masks is not None else None
    with torch.no_grad():
        for batch_in, _, _ in dloader:  # batch_in: B T C H W
            img = batch_in[:, 0]  # B C H W
            img = img.view(img.shape[0], img.shape[1], -1)
            img_nz = torch.where(img == 0, torch.inf, img)
            if masks is None:
                means = means + img.mean(2).sum(0)
            else:
                means = means + torch.sum(img.sum(-1) / nzs, 0)
            mins = torch.min(mins, img.amin(dim=(0, 2)))
            maxs = torch.max(maxs, img.amax(dim=(0, 2)))
            nzmins = torch.min(nzmins, img_nz.amin(dim=(0, 2)))
    if distributed:
        means = torch.tensor(all_reduce_list(means, device=device))
        mins = torch.tensor(all_reduce_list(mins, device=device, op=dist.ReduceOp.MIN))
        maxs = torch.tensor(all_reduce_list(maxs, device=device, op=dist.ReduceOp.MAX))
        nzmins = torch.tensor(
            all_reduce_list(nzmins, device=device, op=dist.ReduceOp.MIN)
        )
    means = means / len(dloader.dataset)
    stds = torch.zeros(num_channels)
    with torch.no_grad():
        for batch_in, _, _ in dloader:
            img = batch_in[:, 0]
            img = img.view(img.shape[0], img.shape[1], -1)
            if masks is not None:
                stds = stds + torch.sum(
                    torch.sum(
                        torch.pow(img - means.unsqueeze(1), 2) * flattened_mask, -1
                    )
                    / flattened_mask.sum(-1),
                    0,
                )
            else:
                stds = (
                    stds
                    + torch.sum(torch.pow(img - means.unsqueeze(1), 2), [0, 2])
                    / img.shape[-1]
                )
        if distributed:
            stds = torch.tensor(all_reduce_list(stds, device=device))
    stds = torch.sqrt(stds / len(dloader.dataset))
    return means, stds, mins, maxs, nzmins


class ERA5Dataset(Dataset):
    def __init__(
        self,
        data_array,
        data_dtype,
        num_prognostic,  # first N channels are prediction targets
        num_forcing=0,  # next M channels are forcing (not predicted, ground-truth at each step)
        static_fields=None,  # list of spatial arrays
        custom_norm=None,
        data_freq=1,
        dt=1,
        history_size=2,
        future_size=1,
        normalize=False,
        dates=None,
    ):
        super().__init__()
        self.data_array = data_array
        self.data_dtype = data_dtype
        self.dt = dt
        self.num_prognostic = num_prognostic
        self.num_forcing = num_forcing
        if custom_norm is None:
            custom_norm = []
        num_dynamic = data_array.shape[1] if not isinstance(data_array, (list, tuple)) else len(data_array)
        num_static = len(static_fields) if static_fields else 0
        num_total = num_dynamic + num_static
        if custom_norm:
            assert len(custom_norm) == num_total, (
                f"custom_norm length ({len(custom_norm)}) must equal "
                f"num_dynamic + num_static ({num_total} = {num_dynamic} + {num_static})"
            )
        self.custom_norm = custom_norm
        if custom_norm:
            self.norm_func = self._custom_normalize
        else:
            self.norm_func = self._normalize
        self.future_size = future_size
        self.history_size = history_size
        self.normalize = normalize
        self.dates = dates
        # Pre-convert static fields to a single tensor (C_static, ...)
        if static_fields is not None and len(static_fields) > 0:
            self.static_tensor = torch.stack(
                [torch.from_numpy(np.array(sf, copy=True)).to(data_dtype) for sf in static_fields]
            )
        else:
            self.static_tensor = None
        self._num_dynamic = num_dynamic
        # Channel index ranges for normalization
        self._dynamic_channels = slice(0, num_dynamic)
        self._prognostic_channels = slice(0, num_prognostic)
        self._target_channels = slice(0, num_prognostic + num_forcing)
        # Pre-normalized static tensor (set when set_centers_scales is called)
        self._static_normalized = None   

    def __len__(self):
        return (
            self.data_array.shape[0]
            - (self.future_size + self.history_size - 1) * self.dt
        )

    def __getitem__(self, index):
        input_field = torch.from_numpy(
            self.data_array[
                index : index + self.dt * self.history_size : self.dt
            ].copy()
        ).to(self.data_dtype)  # (T, C_dynamic, ...)
        target_field = torch.from_numpy(
            self.data_array[
                index + self.dt * self.history_size :
                index + self.dt * (self.history_size + self.future_size) : self.dt,
                :self.num_prognostic + self.num_forcing,
            ].copy()
        ).to(self.data_dtype)  # (T, num_prognostic + num_forcing, ...)
        input_field, target_field = self._postprocess(input_field, target_field)
        # indices as a tensor
        target_idx = torch.arange(
            index + self.dt * self.history_size,
            index + self.dt * (self.history_size + self.future_size),
            self.dt,
            dtype=torch.long,
        )
        return input_field, target_field, target_idx

    def _postprocess(self, input_field, target_field):
        """Normalize dynamic channels, append pre-normalized static fields.

        Static fields are pre-normalized once in set_centers_scales() so they
        are not re-normalized on every call.  If normalization has not been
        enabled (set_centers_scales not called), raw static values are used.
        """
        if self.normalize:
            input_field = self.norm_func(input_field, self._dynamic_channels)
            target_field = self.norm_func(target_field, self._target_channels)
        if self.static_tensor is not None:
            # Use pre-normalized static if available, otherwise raw values
            static = self._static_normalized if self._static_normalized is not None else self.static_tensor
            # Pre-allocate combined (T, C_dynamic + C_static, ...) to avoid torch.cat
            T = input_field.shape[0]
            n_dyn = input_field.shape[1]
            combined = torch.empty(
                T, n_dyn + static.shape[0], *input_field.shape[2:],
                dtype=input_field.dtype,
            )
            combined[:, :n_dyn] = input_field
            combined[:, n_dyn:] = static.unsqueeze(0)  # broadcast (C_static, ...) -> (T, C_static, ...)
            input_field = combined
        return input_field, target_field

    def _normalize(self, img, channels):
        """Normalize using centers/scales for the given channel indices.

        ``channels`` is a slice into the global centers/scales arrays.
        Reshapes to (1, C, 1, ...) for broadcasting with img (T, C, H, W, ...).
        """
        centers = self.centers[channels]
        scales = self.scales[channels]
        shape = [1] * img.dim()
        shape[1] = -1  # channel dimension is always dim 1
        return (img - centers.view(shape)) / scales.view(shape)

    def _custom_normalize(self, img, channels):
        """Custom normalize for the given channel indices."""
        for i, c in enumerate(range(channels.start, channels.stop)):
            norm_type = self.custom_norm[c]
            if norm_type in ("std", "minmax", "na"):
                center = self.centers[c]
                scale = self.scales[c]
                for _ in range(img.dim() - 2):
                    center = center.unsqueeze(-1)
                    scale = scale.unsqueeze(-1)
                img[:, i] = (img[:, i] - center) / scale
            elif norm_type == "log1p":
                img[:, i] = torch.log1p(img[:, i])
            else:
                raise NotImplementedError(
                    f"Unknown normalization method: {norm_type}"
                )
        return img

    def _custom_denormalize(self, img, channels):
        """Inverse of _custom_normalize.  Returns a **new** tensor."""
        out = img.clone()
        for i, c in enumerate(range(channels.start, channels.stop)):
            norm_type = self.custom_norm[c] if self.custom_norm else "std"
            if norm_type in ("std", "minmax", "na"):
                center = self.centers[c].to(img.device)
                scale = self.scales[c].to(img.device)
                for _ in range(img.dim() - 2):
                    center = center.unsqueeze(-1)
                    scale = scale.unsqueeze(-1)
                out[:, i] = out[:, i] * scale + center
            elif norm_type == "log1p":
                out[:, i] = torch.expm1(out[:, i])
            else:
                raise NotImplementedError(
                    f"Unknown normalization method: {norm_type}"
                )
        return out

    def set_centers_scales(self, centers, scales):
        """Set normalization parameters. ``centers`` and ``scales`` are 1-D
        tensors indexed by global channel number (dynamic channels first,
        then static channels)."""
        self.normalize = True
        self.centers = centers.to("cpu")
        self.scales = scales.to("cpu")
        # Pre-normalize static fields once so _postprocess can skip them.
        # The static channel indices start after all dynamic channels.
        if self.static_tensor is not None:
            static_channels = slice(self._num_dynamic, self._num_dynamic + self.static_tensor.shape[0])
            # norm functions expect (T, C, ...), so add a dummy T dim
            static = self.static_tensor.unsqueeze(0).clone()
            static = self.norm_func(static, static_channels)
            self._static_normalized = static.squeeze(0)  # back to (C_static, ...)

    def set_nonzeromins(self, nzmins):
        self.nonzeromins = nzmins.to("cpu")

    def enable_normalization(self, normalize):
        self.normalize = normalize

    def get_bydates(self, dates):
        if self.dates is None:
            raise ValueError("Dates information is not available in this dataset.")
        if isinstance(dates, np.datetime64):
            dates = [dates]
        samples = []
        for date in dates:
            date = np.datetime64(date, "ns")
            indice = (self.dates == date).nonzero()[0]
            if len(indice) == 0:
                raise KeyError(f"No data found for date {date}")
            elif len(indice) > 1:
                raise KeyError(f"Multiple data found for date {date}")
            samples.append(self.__getitem__(indice[0]))
        components = list(zip(*samples))
        return tuple(torch.stack(c) for c in components)


class MultiERA5Dataset(ERA5Dataset):
    def __init__(
        self,
        data_array,  # list of arrays (T, ...) for dynamic variables
        data_dtype,
        num_prognostic,
        num_forcing=0,
        static_fields=None,
        custom_norm=None,
        data_freq=1,
        dt=1,
        history_size=2,
        future_size=1,
        normalize=False,
        dates=None,
    ):
        assert isinstance(
            data_array, (list, tuple)
        ), "data_array must be a list of arrays with shape (T, ...)."
        super().__init__(
            data_array,
            data_dtype,
            num_prognostic,
            num_forcing,
            static_fields,
            custom_norm,
            data_freq,
            dt,
            history_size,
            future_size,
            normalize,
            dates,
        )

    def __len__(self):
        return (
            self.data_array[0].shape[0]
            - (self.future_size + self.history_size - 1) * self.dt
        )

    def __getitem__(self, index):
        # Dynamic input: pre-allocate (T, C_dynamic, ...) and fill per-channel
        # to avoid building a list + torch.stack (which allocates twice).
        # self.data_array is a list of (T, ...) arrays, one per variable.
        sl0 = self.data_array[0][index : index + self.dt * self.history_size : self.dt]
        input_field = torch.empty(sl0.shape[0], len(self.data_array), *sl0.shape[1:], dtype=self.data_dtype)
        input_field[:, 0] = torch.from_numpy(sl0.copy())
        for ic in range(1, len(self.data_array)):
            input_field[:, ic] = torch.from_numpy(
                self.data_array[ic][index : index + self.dt * self.history_size : self.dt].copy()
            )
        # Target: first num_prognostic channels (prediction targets) + num_forcing channels (ground-truth forcing)
        tgt_start = index + self.dt * self.history_size
        tgt_end = index + self.dt * (self.history_size + self.future_size)
        num_target_chans = self.num_prognostic + self.num_forcing
        sl0 = self.data_array[0][tgt_start : tgt_end : self.dt]
        target_field = torch.empty(sl0.shape[0], num_target_chans, *sl0.shape[1:], dtype=self.data_dtype)
        target_field[:, 0] = torch.from_numpy(sl0.copy())
        for oc in range(1, num_target_chans):
            target_field[:, oc] = torch.from_numpy(
                self.data_array[oc][tgt_start : tgt_end : self.dt].copy()
            )
        input_field, target_field = self._postprocess(input_field, target_field)
        # indices as a tensor
        target_idx = torch.arange(
            index + self.dt * self.history_size,
            index + self.dt * (self.history_size + self.future_size),
            self.dt,
            dtype=torch.long,
        )
        return input_field, target_field, target_idx
