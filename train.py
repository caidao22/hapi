import torch
import torch.nn as nn
import torch.optim as optim
import timeit
import numpy as np

from dataloader import get_dataloaders
from swin_transformer_v2 import SwinTransformerV2

data_array = np.load("./data_2000-2002.npz")['data']
load_variables = ["runoff", "surface_latent_heat_flux", "surface_pressure", "surface_sensible_heat_flux", "surface_solar_radiation_downwards"]

train_dataloader, val_dataloader = get_dataloaders(1, data_array, in_channels=[0,1,2,3,4], out_channels=[0])

device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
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
        ).to(device, dtype = torch.get_default_dtype())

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

def train():
    tr_loss = []
    tr_time = 0
    for epoch in range(0, 100):
        for i, (input, target) in enumerate(train_dataloader):
            import pdb;pdb.set_trace()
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
            if i == 0 or (i+1) / print_rate == 0:
                print("        [%d, %5d] Loss = %1.2e" % (epoch + 1, i + 1, loss.item()))
            # scheduler.step(valid_logs['valid_loss'])

if __name__ == '__main__':
    train()
