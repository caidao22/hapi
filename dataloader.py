import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


def get_dataloaders(
    batch_size,
    data_array,
    in_channels=[0],
    out_channels=[0],
    split=(0.9, 0.1),
    distributed=None,
    steps=1, # single step by default
    dates=None,
):
    train_ds = ERA5Dataset(
        data_array[: int(data_array.shape[0] * split[0])],
        torch.get_default_dtype(),
        in_channels,
        out_channels,
        dt=1, # one step ahead
        n_future=steps,
        dates=dates[: int(dates.shape[0] * split[0])] if dates is not None else None,
    )
    if distributed:
        sampler = DistributedSampler(train_ds)  # shuffles by default
    else:
        sampler = None
    train_dataloader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        pin_memory=torch.cuda.is_available(),
    )
    means = torch.zeros(len(in_channels))
    for img, _, _ in train_dataloader:
        img = img.view(img.shape[0], img.shape[1], -1)
        means = means + img.mean(2).sum(0)
    means = means / len(train_dataloader.dataset)
    stds = torch.zeros(len(in_channels))
    for img, _, _ in train_dataloader:
        img = img.view(img.shape[0], img.shape[1], -1)
        stds = (
            stds + ((img - means.unsqueeze(1)) ** 2).sum([0, 2]) / img.shape[-1]
        )  # try to avoid overflow
    stds = torch.sqrt(stds / len(train_dataloader.dataset))
    train_ds.set_means_stds(means, stds)
    val_ds = ERA5Dataset(
        data_array[
            int(data_array.shape[0] * split[0]) : int(
                data_array.shape[0] * (split[0] + split[1])
            )
        ],
        torch.get_default_dtype(),
        in_channels=in_channels,
        out_channels=out_channels,
        dt=1,
        n_future=steps,
        normalize=True,
        data_means=means,
        data_stds=stds,
        dates=dates[
            int(dates.shape[0] * split[0]) : int(
                dates.shape[0] * (split[0] + split[1])
            )
        ] if dates is not None else None,
    )
    val_dataloader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    return train_dataloader, val_dataloader, sampler


class ERA5Dataset(Dataset):
    def __init__(
        self,
        data_array,
        data_dtype,
        in_channels,
        out_channels,
        data_freq=1,  # data frequency
        dt=1,  # step size, by default one step ahead
        n_future=1,  # number of future steps
        normalize=False,
        data_means=None,
        data_stds=None,
        dates=None,
    ):
        super().__init__()
        self.data_array = torch.from_numpy(data_array).to(data_dtype)
        self.dt = dt
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_future = n_future
        self.normalize = normalize
        self.means = data_means
        self.stds = data_stds
        self.dates = dates

    def __len__(self):
        return self.data_array.shape[0] - self.n_future * self.dt

    def __getitem__(self, index):
        input_field = self.data_array[index, self.in_channels]
        target_field = self.data_array[
            index + self.dt : index + self.dt * (self.n_future + 1) : self.dt,
            self.out_channels,
        ]
        target_field = target_field.reshape((-1,) + target_field.shape[2:])
        if self.normalize:
            input_field = self._normalize(input_field, self.in_channels)
            target_field = self._normalize(
                target_field, self.out_channels, repeat_times=self.n_future
            )
        return input_field, target_field, index

    def _normalize(self, img, channels, repeat_times=1):
        if self.normalize:
            means = self.means[channels].repeat(repeat_times)
            stds = self.stds[channels].repeat(repeat_times)
            for _ in range(img.dim() - 1):
                means = means.unsqueeze(-1)
                stds = stds.unsqueeze(-1)
            img = (img - means) / stds
        return img

    def set_means_stds(self, means, stds):
        self.normalize = True
        self.means = means
        self.stds = stds
