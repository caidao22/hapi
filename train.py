import torch
import torch.nn as nn
import torch.optim as optim
import timeit
import numpy as np
import shutil
import argparse

from dataloader import get_dataloaders
from swin_transformer_v2 import SwinTransformerV2
from distributed import DistributedSetup, ismain, barrier

load_variables = [
    "runoff",
    "total_precipitation",
    "total_evaporation",
    "volumetric_soil_water_layer_1",
    "surface_solar_radiation_downwards",
]
data_list = [[] for _ in range(len(load_variables))]
for k in range(len(load_variables)):
    data_list[k] = np.load(f"./preprocessed_data/{load_variables[k]}_2000-2002.npz")[
        "data"
    ]
data_array = np.stack(data_list, axis=1)

conn = DistributedSetup()
device = conn.device

train_dataloader, val_dataloader, sampler = get_dataloaders(
    1,
    data_array,
    in_channels=[0, 1, 2, 3, 4],
    out_channels=[0],
    distributed=conn.isdistributed,
)

model = SwinTransformerV2(
    img_size=(64, 64),
    in_chans=5,
    out_chans=1,
    patch_size=1,
    embed_dim=96,
    window_size=2,
    patch_norm=False,
    drop_path_rate=0.1,
    full_pos_embed=True,
    rel_pos=False,
    depths=(2, 2, 4),
).to(device, dtype=torch.get_default_dtype())

if conn.isdistributed:
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[conn.gpu], output_device=conn.gpu, static_graph=True
    )

print_model = True
if print_model and ismain():
    from torchinfo import summary

    summary(model, (10, 5, 64, 64), device=device)

optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    amsgrad=False,
    betas=(0.9, 0.999),
    eps=1e-14,
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=10, factor=0.5, min_lr=0
)

loss_obj = nn.L1Loss()
print_rate = 1000


def save_checkpoint(state, is_best, filepath=".", filename="checkpoint"):
    modelfile = filepath + "/" + filename + ".pth.tar"
    torch.save(state, modelfile)
    if is_best:
        shutil.copy(modelfile, filepath + "/model_best.pth.tar")


def train():
    tr_loss = []
    for epoch in range(0, 100):
        tr_time = 0
        if conn.isdistributed:
            sampler.set_epoch(epoch)
        for i, (input, target, _) in enumerate(train_dataloader):
            tr_start = timeit.default_timer()
            input, target = input.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(input)
            loss = loss_obj(output, target)
            loss.backward()
            optimizer.step()
            tr_loss.append(loss.item())
            tr_end = timeit.default_timer()
            tr_time += tr_end - tr_start
            if ismain() and (i == 0 or (i + 1) % print_rate == 0):
                print(
                    "        [%d, %5d] Loss = %1.2e" % (epoch + 1, i + 1, loss.item())
                )
            # scheduler.step(valid_logs['valid_loss'])
        if ismain():
            print("Training time for epoch %d: %.3fs" % (epoch + 1, tr_time))
            is_best = True
            state = {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            save_checkpoint(state, is_best)
        barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default='./config/singlestep.yaml', type=str)
    args = parser.parse_args()
    train()
