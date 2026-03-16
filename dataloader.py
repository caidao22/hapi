"""Dataloaders for ERA5-like gridded data.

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


def get_dataloaders(
    batch_size,
    data_array,  # (C, T, ...) or list of (T, ...) for dynamic variables
    num_prognostic,  # first N dynamic variables are prediction targets
    num_forcing=0,  # next M dynamic variables are forcing (not predicted, ground-truth at each step)
    static_fields=None,  # list of spatial arrays for static variables
    custom_norm=None,  # normalization identifiers for all channels (dynamic + static)
    history_size=2,
    split=(0.9, 0.1),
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
    if custom_norm is None:
        custom_norm = []
    # data_array is either a single (C, T, ...) array or a list of (T, ...) arrays
    # (one per variable, e.g. from memory-mapped files).  The list form uses
    # MultiERA5Dataset which indexes as data_array[c][t, ...].
    is_multi = isinstance(data_array, (list, tuple))
    if not is_multi:
        data_array = np.ascontiguousarray(np.swapaxes(data_array, 0, 1))  # (C, T, ...) -> (T, C, ...)
    if is_multi:
        train_ds = MultiERA5Dataset(
            [da[: int(da.shape[0] * split[0])] for da in data_array],
            torch.get_default_dtype(),
            num_prognostic=num_prognostic,
            num_forcing=num_forcing,
            static_fields=static_fields,
            custom_norm=custom_norm,
            dt=dt,
            history_size=history_size,
            future_size=steps,
            dates=(
                dates[: int(dates.shape[0] * split[0])] if dates is not None else None
            ),
        )
    else:
        train_ds = ERA5Dataset(
            data_array[: int(data_array.shape[0] * split[0])],
            torch.get_default_dtype(),
            num_prognostic=num_prognostic,
            num_forcing=num_forcing,
            static_fields=static_fields,
            custom_norm=custom_norm,
            dt=dt,
            history_size=history_size,
            future_size=steps,
            dates=(
                dates[: int(dates.shape[0] * split[0])] if dates is not None else None
            ),
        )
    train_ds.variables = list(variables or [])
    if distributed:
        train_sampler = DistributedSampler(train_ds)  # shuffles by default
    else:
        train_sampler = None
    train_dataloader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        prefetch_factor=1 if num_workers > 0 else None,
        persistent_workers=persistent_workers and num_workers > 0,
    )

    if split[1] > 0:
        if is_multi:
            val_ds = MultiERA5Dataset(
                [
                    da[
                        int(da.shape[0] * split[0]) : int(
                            da.shape[0] * (split[0] + split[1])
                        ),
                    ]
                    for da in data_array
                ],
                torch.get_default_dtype(),
                num_prognostic=num_prognostic,
                num_forcing=num_forcing,
                static_fields=static_fields,
                custom_norm=custom_norm,
                dt=dt,
                history_size=history_size,
                future_size=steps,
                dates=(
                    dates[
                        int(dates.shape[0] * split[0]) : int(
                            dates.shape[0] * (split[0] + split[1])
                        )
                    ]
                    if dates is not None
                    else None
                ),
            )
            val_ds.variables = list(variables or [])
        else:
            val_ds = ERA5Dataset(
                data_array[
                    int(data_array.shape[0] * split[0]) : int(
                        data_array.shape[0] * (split[0] + split[1])
                    ),
                ],
                torch.get_default_dtype(),
                num_prognostic=num_prognostic,
                num_forcing=num_forcing,
                static_fields=static_fields,
                custom_norm=custom_norm,
                dt=dt,
                history_size=history_size,
                future_size=steps,
                dates=(
                    dates[
                        int(dates.shape[0] * split[0]) : int(
                            dates.shape[0] * (split[0] + split[1])
                        )
                    ]
                    if dates is not None
                    else None
                ),
            )
            val_ds.variables = list(variables or [])
        if distributed:
            val_sampler = DistributedSampler(
                val_ds, shuffle=False
            )  # no need to shuffle for validation
        else:
            val_sampler = None
        val_dataloader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,  # no need to shuffle for validation
            sampler=val_sampler,
            pin_memory=torch.cuda.is_available(),
            num_workers=2,
            prefetch_factor=1,
            persistent_workers=True,
        )
    else:
        val_ds = None
        val_sampler = None
        val_dataloader = None

    # Determine total number of input channels (dynamic + static)
    if is_multi:
        num_dynamic = len(data_array)
    else:
        num_dynamic = data_array.shape[1]  # after swapaxes: (T, C, ...)
    num_static = len(static_fields) if static_fields else 0
    num_total = num_dynamic + num_static

    # Load or compute raw statistics (dataset property, independent of custom_norm)
    if stats_path is not None and _stats_cache_matches(stats_path, train_ds.variables):
        with np.load(stats_path) as stats:
            means = torch.from_numpy(stats["means"])
            stds = torch.from_numpy(stats["stds"])
            mins = torch.from_numpy(stats["mins"])
            maxs = torch.from_numpy(stats["maxs"])
            nzmins = torch.from_numpy(stats["nzmins"])
    else:
        means, stds, mins, maxs, nzmins = compute_dataloader_stats(
            train_dataloader,
            num_total,
            distributed=distributed,
            device=device,
            masks=masks,
        )
        if ismain() and stats_path is not None:
            np.savez(
                stats_path,
                variables=np.array(train_ds.variables, dtype=object),
                means=means,
                stds=stds,
                mins=mins,
                maxs=maxs,
                nzmins=nzmins,
            )

    # Derive centers/scales from raw stats + custom_norm (always recomputed)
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
    train_ds.set_centers_scales(centers, scales)
    train_ds.set_nonzeromins(nzmins)
    if val_ds is not None:
        val_ds.set_centers_scales(centers, scales)
        val_ds.set_nonzeromins(nzmins)
    return train_dataloader, val_dataloader, train_sampler, val_sampler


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
