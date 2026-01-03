import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import numpy as np
from distributed import ismain,all_reduce_list
import os.path


def get_dataloaders(
    batch_size,
    data_array,  # (C, T, H, W)
    in_channels=[0],  # allows to create a dataset with selected variables
    out_channels=[0],
    custom_norm=[],  # a list of identifiers, size=data_array.shape[0]
    history_size=2,
    split=(0.9, 0.1),
    distributed=None,
    device=None,
    steps=1,  # single step by default
    dt=1,  # stride for generating data, e.g. dt=2 for hourly data means the data interval is 2 hours, by default we do one step ahead
    dates=None,
    masks=None,
    stats_path=None,
    compute_stats=True,
):
    is_multi = isinstance(data_array, (list, tuple))
    if not is_multi:
        data_array = np.swapaxes(data_array, 0, 1)  # (C, T, H, W) -> (T, C, H, W)
    if is_multi:
        train_ds = MultiERA5Dataset(
            [da[: int(da.shape[0] * split[0])] for da in data_array],
            torch.get_default_dtype(),
            in_channels,
            out_channels,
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
            in_channels,
            out_channels,
            custom_norm=custom_norm,
            dt=dt,
            history_size=history_size,
            future_size=steps,
            dates=(
                dates[: int(dates.shape[0] * split[0])] if dates is not None else None
            ),
        )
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
                in_channels,
                out_channels,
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
        else:
            val_ds = ERA5Dataset(
                data_array[
                    int(data_array.shape[0] * split[0]) : int(
                        data_array.shape[0] * (split[0] + split[1])
                    ),
                ],
                torch.get_default_dtype(),
                in_channels,
                out_channels,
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
        )
    else:
        val_sampler = None
        val_dataloader = None
    have_stats = False
    if stats_path is not None and os.path.exists(stats_path):
        with np.load(stats_path) as stats:
            means = torch.from_numpy(stats["means"])
            stds = torch.from_numpy(stats["stds"])
            mins = torch.from_numpy(stats["mins"])
            maxs = torch.from_numpy(stats["maxs"])
            nzmins = torch.from_numpy(stats["nzmins"])
        have_stats = True
    elif compute_stats:
        # Compute centers and scales on CPU
        means, stds, mins, maxs, nzmins = compute_dataloader_stats(
            train_dataloader,
            in_channels,
            distributed=distributed,
            device=device,
            masks=masks,
        )
        have_stats = True
        if ismain() and stats_path is not None:
            np.savez(
                stats_path,
                means=means,
                stds=stds,
                mins=mins,
                maxs=maxs,
                nzmins=nzmins,
            )
    if have_stats:
        centers = means
        scales = stds
        if custom_norm:  # not empty
            for i in in_channels:
                if custom_norm[i] == "minmax":
                    centers[i] = mins[i]
                    scales[i] = maxs[i]
                if custom_norm[i] == "na":
                    centers[i] = 0
                    scales[i] = 1
        train_ds.set_centers_scales(centers, scales)  # set normalize flag to true
        train_ds.set_nonzeromins(nzmins)  # set bounds
        val_ds.set_centers_scales(centers, scales)  # set normalize flag to true
        val_ds.set_nonzeromins(nzmins)  # set bounds
    return train_dataloader, val_dataloader, train_sampler, val_sampler


def compute_dataloader_stats(
    dloader, in_channels, distributed=None, device=None, masks=None
):
    means = torch.zeros(len(in_channels))
    mins = torch.full((len(in_channels),), torch.finfo(means.dtype).max)
    maxs = torch.full((len(in_channels),), torch.finfo(means.dtype).min)
    nzmins = torch.full((len(in_channels),), torch.finfo(means.dtype).max)
    if masks is not None:
        nzs = masks.sum((1, 2))
    flattened_mask = masks.view(masks.shape[0], -1)
    with torch.no_grad():
        for (
            batch_in,
            _,
            _,
        ) in dloader:  # batch_in: B T C H W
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
    stds = torch.zeros(len(in_channels))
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
                )  # try to avoid overflow
        if distributed:
            stds = torch.tensor(all_reduce_list(stds, device=device))
    stds = torch.sqrt(stds / len(dloader.dataset))
    return means, stds, mins, maxs, nzmins


class ERA5Dataset(Dataset):
    def __init__(
        self,
        data_array,
        data_dtype,
        in_channels,
        out_channels,
        custom_norm=[],  # customize normalization for each variable
        data_freq=1,  # data frequency
        dt=1,  # step size, by default one step ahead
        history_size=2,  # number of steps (past+current) in input
        future_size=1,  # number of future steps in target
        normalize=False,
        dates=None,
    ):
        super().__init__()
        self.data_array = data_array
        self.data_dtype = data_dtype
        self.dt = dt
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.custom_norm = custom_norm
        if custom_norm:
            self.norm_func = self._custom_normalize
        else:
            self.norm_func = self._normalize
        self.future_size = future_size
        self.history_size = history_size
        self.normalize = normalize
        self.dates = dates

    def __len__(self):
        return (
            self.data_array.shape[0]
            - (self.future_size + self.history_size - 1) * self.dt
        )

    def __getitem__(self, index):
        input_field = torch.from_numpy(
            self.data_array[
                index : index + self.dt * self.history_size : self.dt, self.in_channels
            ]
        ).to(self.data_dtype)
        target_field = torch.from_numpy(
            self.data_array[
                index
                + self.dt * self.history_size : index
                + self.dt * (self.history_size + self.future_size) : self.dt,
                self.out_channels,
            ]
        ).to(self.data_dtype)
        # input_field = torch.from_numpy(self.data_array[0: 2, self.in_channels]).to(self.data_dtype)
        if self.normalize:
            input_field = self.norm_func(input_field, self.in_channels)
            target_field = self.norm_func(target_field, self.out_channels)
        # indices as a tensor (shape: [self.future_size], dtype: long)
        target_idx = torch.arange(
            index + self.dt * self.history_size,
            index + self.dt * (self.history_size + self.future_size),
            self.dt,
            dtype=torch.long,
        )
        return input_field, target_field, target_idx

    def _normalize(self, img, channels):
        centers = self.centers[channels]
        scales = self.scales[channels]
        for _ in range(img.dim() - 2):
            centers = centers.unsqueeze(-1)
            scales = scales.unsqueeze(-1)
        img = (img - centers) / scales
        return img

    def _custom_normalize(self, img, channels):
        for i, c in enumerate(channels):
            if (
                self.custom_norm[c] == "std"
                or self.custom_norm[c] == "minmax"
                or self.custom_norm[c] == "na"
            ):
                center = self.centers[c]
                scale = self.scales[c]
                for _ in range(img.dim() - 2):
                    center = center.unsqueeze(-1)
                    scale = scale.unsqueeze(-1)
                img[:, i] = (img[:, i] - center) / scale
            elif self.custom_norm[c] == "log1p":
                img[:, i] = torch.log1p(img[:, i])
            else:
                raise NotImplementedError(
                    f"Unkown normalization method: {self.custom_norm[c]}"
                )
        return img

    def set_centers_scales(self, centers, scales):
        self.normalize = True
        self.centers = centers.to("cpu")
        self.scales = scales.to("cpu")

    def set_nonzeromins(self, nzmins):
        self.nonzeromins = nzmins.to("cpu")

    def enable_normalization(self, normalize):
        self.normalize = normalize

    def get_bydates(self, dates):
        if self.dates is None:
            raise ValueError("Dates information is not available in this dataset.")
        if isinstance(dates, np.datetime64):  # normalize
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
        # unpack list of tuples -> tuple of lists
        components = list(zip(*samples))
        # stack each component (assuming tensors of same shape)
        return tuple(torch.stack(c) for c in components)


class MultiERA5Dataset(ERA5Dataset):
    def __init__(
        self,
        data_array,  # list of arrays (T, H, W) for all variables
        data_dtype,
        in_channels,
        out_channels,
        custom_norm=[],  # customize normalization for each variable
        data_freq=1,  # data frequency
        dt=1,  # step size, by default one step ahead
        history_size=2,  # number of steps (past+current) in input
        future_size=1,  # number of future steps in target
        normalize=False,
        dates=None,
    ):
        assert isinstance(
            data_array, (list, tuple)
        ), "data_array must be a list of 3D arrays (T, H, W)."
        super().__init__(
            data_array,
            data_dtype,
            in_channels,
            out_channels,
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
        input_field = []
        for ic in self.in_channels:
            sl = self.data_array[ic][
                index : index + self.dt * self.history_size : self.dt
            ]
            input_field.append(torch.from_numpy(sl.copy()).to(self.data_dtype))
        input_field = torch.stack(input_field, dim=1)  # (T, C, H, W)
        target_field = []
        for oc in self.out_channels:
            sl = self.data_array[oc][
                index
                + self.dt * self.history_size : index
                + self.dt * (self.history_size + self.future_size) : self.dt
            ]
            target_field.append(torch.from_numpy(sl.copy()).to(self.data_dtype))
        target_field = torch.stack(target_field, dim=1)  # (T, C, H, W)
        # input_field = torch.from_numpy(self.data_array[0: 2, self.in_channels]).to(self.data_dtype)
        if self.normalize:
            input_field = self.norm_func(input_field, self.in_channels)
            target_field = self.norm_func(target_field, self.out_channels)
        # indices as a tensor (shape: [self.future_size], dtype: long)
        target_idx = torch.arange(
            index + self.dt * self.history_size,
            index + self.dt * (self.history_size + self.future_size),
            self.dt,
            dtype=torch.long,
        )
        return input_field, target_field, target_idx
