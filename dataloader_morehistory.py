import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import numpy as np
from distributed import all_reduce_list


def get_dataloaders(
    batch_size,
    data_array,  # (C, B, H, W)
    in_channels=[0], # allows to create a dataset with selected variables
    out_channels=[0],
    custom_norm=[], # a list of identifiers, size=data_array.shape[0]
    split=(0.9, 0.1),
    distributed=None,
    device=None,
    steps=1,  # single step by default
    dt=1,  # stride for generating data, e.g. dt=2 for hourly data means the data interval is 2 hours, by default we do one step ahead
    dates=None,
):
    train_ds = ERA5Dataset(
        data_array[:, : int(data_array.shape[1] * split[0])],
        torch.get_default_dtype(),
        in_channels,
        out_channels,
        custom_norm=custom_norm,
        dt=dt,
        n_future=steps,
        dates=dates[: int(dates.shape[0] * split[0])] if dates is not None else None,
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
    means = torch.zeros(len(in_channels))
    # dataset not normalized yet
    for batch_in, _, _ in train_dataloader: # batch_in: B T C H W
        img = batch_in[:, 0] # B C H W
        img = img.view(img.shape[0], img.shape[1], -1)
        means = means + img.mean(2).sum(0)
    if distributed:
        with torch.no_grad():
            means = torch.tensor(all_reduce_list(means.to(device), device=device))
    means = means / len(train_dataloader.dataset)
    stds = torch.zeros(len(in_channels))
    for batch_in, _, _ in train_dataloader:
        img = batch_in[:, 0]
        img = img.view(img.shape[0], img.shape[1], -1)
        stds = (
            stds + ((img - means.unsqueeze(1)) ** 2).sum([0, 2]) / img.shape[-1]
        )  # try to avoid overflow
    if distributed:
        with torch.no_grad():
            stds = torch.tensor(all_reduce_list(stds.to(device), device=device))
    stds = torch.sqrt(stds / len(train_dataloader.dataset))
    train_ds.set_means_stds(means, stds) # set normalize flag to true
    print(means, stds)
    if split[1] > 0:
        val_ds = ERA5Dataset(
            data_array[
                :,
                int(data_array.shape[1] * split[0]) : int(
                    data_array.shape[1] * (split[0] + split[1])
                ),
            ],
            torch.get_default_dtype(),
            in_channels,
            out_channels,
            custom_norm=custom_norm,
            dt=dt,
            n_future=steps,
            normalize=True,
            data_means=means,
            data_stds=stds,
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
            val_sampler = DistributedSampler(val_ds)  # shuffles by default
        else:
            val_sampler = None
        val_dataloader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=(val_sampler is None),
            sampler=val_sampler,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        val_sampler = None
        val_dataloader = None
    return train_dataloader, val_dataloader, train_sampler, val_sampler


class ERA5Dataset(Dataset):
    def __init__(
        self,
        data_array,
        data_dtype,
        in_channels,
        out_channels,
        custom_norm=[], # customize normalization for each variable
        data_freq=1,  # data frequency
        dt=1,  # step size, by default one step ahead
        n_future=1,  # number of future steps in target
        n_history=2, # number of steps (past+current) in input
        normalize=False,
        data_means=None,
        data_stds=None,
        dates=None,
    ):
        super().__init__()
        self.data_array = np.swapaxes(data_array, 0, 1)  # (C, T, H, W) -> (T, C, H, W)
        self.data_dtype = data_dtype
        self.dt = dt
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.custom_norm = custom_norm
        if custom_norm:
            self.norm_func = self._custom_normalize
        else:
            self.norm_func = self._normalize
        self.n_future = n_future
        self.n_history = n_history
        self.normalize = normalize
        self.means = data_means
        self.stds = data_stds
        self.dates = dates

    def __len__(self):
        return self.data_array.shape[0] - (self.n_future + self.n_history - 1) * self.dt

    def __getitem__(self, index):
        input_field = torch.from_numpy(self.data_array[index : index + self.dt * self.n_history : self.dt, self.in_channels]).to(
            self.data_dtype
        )
        target_field = torch.from_numpy(
            self.data_array[
                index + self.dt * self.n_history : index + self.dt * (self.n_history + self.n_future) : self.dt,
                self.out_channels,
            ]
        ).to(self.data_dtype)
        # input_field = torch.from_numpy(self.data_array[0: 2, self.in_channels]).to(self.data_dtype)
        if self.normalize:
            input_field = self.norm_func(input_field, self.in_channels)
            target_field = self.norm_func(target_field, self.out_channels)
        return input_field, target_field, index + self.dt * (self.n_history - 1)

    def _normalize(self, img, channels):
        means = self.means[channels]
        stds = self.stds[channels]
        for _ in range(img.dim() - 2):
            means = means.unsqueeze(-1)
            stds = stds.unsqueeze(-1)
        img = (img - means) / stds
        return img
    
    def _custom_normalize(self, img, channels):
        for i, c in enumerate(channels):
            if self.custom_norm[c] == "std":
                mean = self.means[c]
                std = self.stds[c]
                for _ in range(img.dim() - 2):
                    mean = mean.unsqueeze(-1)
                    std = std.unsqueeze(-1)
                img[:, i] = (img[:, i] - mean) / std
            elif self.custom_norm[c] == "logp1":
                img[:, i] = torch.log1p(img[:, i])
            else:
                raise NotImplementedError(
                    f"Unkown normalization method: {self.custom_norm[c]}"
                )
        return img

    def set_means_stds(self, means, stds):
        self.normalize = True
        self.means = means.to("cpu")
        self.stds = stds.to("cpu")
