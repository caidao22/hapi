import torch
import torch.nn as nn
import torch.optim as optim
import timeit
import numpy as np
import shutil
import argparse
from ruamel.yaml import YAML
import os

from dataloader import get_dataloaders
from swin_transformer_v2 import SwinTransformerV2
import torch.distributed as dist
from distributed import DistributedSetup, ismain, barrier, all_reduce_scalar

parser = argparse.ArgumentParser()
parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
args = parser.parse_args()

with open(os.path.abspath(args.yaml_config)) as stream:
    yaml = YAML()
    config = yaml.load(stream)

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
    out_channels=[0, 1, 2, 3, 4],
    distributed=conn.isdistributed,
    steps=config["steps"],
)

model = SwinTransformerV2(
    img_size=(64, 64),
    in_chans=5,
    out_chans=5,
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

if config["scheduler"] == "CosineAnnelingLR":
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["max_epochs"], last_epoch=-1
    )
if config["scheduler"] == "ReduceLROnPlateau":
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


def train_one_epoch(epoch):
    tr_time = 0
    tr_loss = []
    for i, (input, target, _) in enumerate(train_dataloader):
        tr_start = timeit.default_timer()
        input, target = input.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(input)
        loss = loss_obj(output, target)
        loss.backward()
        optimizer.step()
        if conn.isdistributed:
            tr_loss.append(all_reduce_scalar(loss, device, op=dist.ReduceOp.AVG))
        else:
            tr_loss.append(loss.item())
        tr_end = timeit.default_timer()
        tr_time += tr_end - tr_start
        if ismain() and (i == 0 or (i + 1) % print_rate == 0):
            print("        [%d, %5d] TR Loss = %1.2e" % (epoch + 1, i + 1, loss.item()))
    logs = {"loss": np.mean(tr_loss)}
    if ismain():
        print(
            "    Train Epoch %d: Time = %.3fs Avg Loss = %1.2e LR = %.3e"
            % (epoch + 1, tr_time, np.mean(tr_loss), optimizer.param_groups[0]["lr"])
        )
    return tr_time, logs


def valid_weighted_mse(output, target, weight):
    weight = weight[None, :, None, None]
    wmse = (weight * (output - target) ** 2).mean()
    return wmse


def validate_one_epoch(epoch):
    val_time = 0
    val_loss = []
    val_wmse = []
    with torch.no_grad():
        for i, (input, target, _) in enumerate(val_dataloader):
            val_start = timeit.default_timer()
            input, target = input.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(input)
            loss = loss_obj(output, target)
            weighted_mse = valid_weighted_mse(
                output, target, torch.tensor([1, 0, 0, 0, 0], device=device)
            )
            if conn.isdistributed:
                val_loss.append(all_reduce_scalar(loss, device, op=dist.ReduceOp.AVG))
                val_wmse.append(
                    all_reduce_scalar(weighted_mse, device, op=dist.ReduceOp.AVG)
                )
            else:
                val_loss.append(loss.item())
                val_wmse.append(weighted_mse.item())
            val_end = timeit.default_timer()
            val_time += val_end - val_start
            if ismain() and (i == 0 or (i + 1) % print_rate == 0):
                print(
                    "        [%d, %5d] Val Loss = %1.2e"
                    % (epoch + 1, i + 1, loss.item())
                )
    logs = {"val_loss": np.mean(val_loss), "val_wmse": np.mean(val_wmse)}
    if ismain():
        print(
            "    Validate Epoch %d: Time = %.3fs Avg Loss = %1.2e Avg WMSE = %1.2e"
            % (epoch + 1, val_time, np.mean(val_loss), np.mean(val_wmse))
        )
    return val_time, logs


def train():
    for epoch in range(0, config["max_epochs"]):
        if conn.isdistributed:
            sampler.set_epoch(epoch)
        tr_time, tr_logs = train_one_epoch(epoch)
        val_time, val_logs = validate_one_epoch(epoch)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(tr_logs["loss"])
        else:
            scheduler.step()
        if ismain():
            is_best = True
            state = {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            filepath = f"./result_steps{config['steps']}"
            if not os.path.exists(filepath):
                os.makedirs(filepath)
            save_checkpoint(state, is_best, filepath=filepath)
        barrier()


if __name__ == "__main__":
    train()
