import torch
import torch.nn as nn
import torch.optim as optim
import timeit
import numpy as np
import shutil
import argparse
from ruamel.yaml import YAML
import os

from lr_scheduler import build_scheduler
from dataloader import get_dataloaders
from swin_transformer_v2 import SwinTransformerV2
import torch.distributed as dist
from distributed import DistributedSetup, ismain, barrier, all_reduce_scalar
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present


class trainer:
    def __init__(self, config, args):
        self.config = config
        self.args = args
        self.print_rate = 10  # frequency of printing the details
        self.conn = DistributedSetup()
        self.device = self.conn.device
        # load the data array from npz files
        load_variables = config["in_variables"]
        data_list = [[] for _ in range(len(load_variables))]
        for k in range(len(load_variables)):
            data_list[k] = np.load(
                f"./preprocessed_data/{load_variables[k]}_2000-2002.npz"
            )["data"]
        data_array = np.stack(data_list, axis=1)
        self.train_dataloader, self.val_dataloader, self.sampler = get_dataloaders(
            config["batch_size"],
            data_array,
            in_channels=[*range(len(config["in_variables"]))],
            out_channels=[*range(len(config["out_variables"]))],
            distributed=self.conn.isdistributed,
            steps=config["steps"],
        )

    def get_model(self):
        print_model = True
        model = SwinTransformerV2(
            img_size=(64, 64),
            in_chans=len(self.config["in_variables"]),
            out_chans=len(self.config["out_variables"]),
            patch_size=1,
            embed_dim=96,
            window_size=2,
            patch_norm=False,
            drop_path_rate=0.1,
            full_pos_embed=True,
            rel_pos=False,
            depths=(2, 2, 4),
        ).to(self.device, dtype=torch.get_default_dtype())
        if self.conn.isdistributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.conn.gpu],
                output_device=self.conn.gpu,
                static_graph=True,
            )
        if print_model and ismain():
            from torchinfo import summary

            summary(
                model,
                (config["batch_size"], len(self.config["in_variables"]), 64, 64),
                device=self.device,
            )
        return model

    def train(self):
        self.current_epoch = 0
        self.best_val_metric = float("inf")
        self.model = self.get_model()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config["TRAIN"]["BASE_LR"],
            amsgrad=False,
            betas=(0.9, 0.999),
            eps=1e-14,
        )
        self.lr_scheduler = build_scheduler(
            self.config,
            self.optimizer,
            len(self.train_dataloader),
        )
        filepath = self.config["outdir"]
        if ismain() and not os.path.exists(filepath):
            os.makedirs(filepath)
        self.config["checkpoint_path"] = filepath  # add a new entry
        if self.config["hot_start"]:
            self.restore_checkpoint(load_best=False, filepath=filepath)

        self.loss_obj = nn.L1Loss()

        for epoch in range(self.current_epoch, self.config["TRAIN"]["EPOCHS"]):
            if self.conn.isdistributed:
                self.sampler.set_epoch(epoch)
            tr_time, tr_logs = self.train_one_epoch(epoch)
            val_time, val_logs = self.validate_one_epoch(epoch)
            if val_logs["val_loss"] < self.best_val_metric:
                self.best_val_metric = val_logs["val_loss"]
                is_best = True
            else:
                is_best = False
            if ismain():
                state = {
                    "epoch": epoch + 1,
                    "best_val_metric": val_logs["val_loss"],
                    "model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                }
                self.save_checkpoint(
                    state, is_best, filepath=self.config["checkpoint_path"]
                )
            barrier()

    def save_checkpoint(self, state, is_best, filepath=".", filename="checkpoint"):
        modelfile = filepath + "/" + filename + ".pth.tar"
        torch.save(state, modelfile)
        if is_best:
            shutil.copy(modelfile, filepath + "/model_best.pth.tar")

    def restore_checkpoint(self, load_best=True, filepath=".", filename="checkpoint"):
        modelfile = filepath + (
            "/model_best.pth.tar" if load_best else "/" + filename + ".pth.tar"
        )
        state = torch.load(modelfile, map_location=self.conn.device, weights_only=False)
        self.current_epoch = state["epoch"]
        if "best_val_metric" in state:
            self.best_val_metric = state["best_val_metric"]
            if ismain():
                print(
                    "Restoring checkpoint at Epoch %d with the metric %1.2e"
                    % (self.current_epoch, self.best_val_metric)
                    + (" (best)" if load_best else "")
                )
        nn.modules.utils.consume_prefix_in_state_dict_if_present(
            state["model_state"], "module."
        )
        if self.conn.world_size == 1:
            self.model.load_state_dict(state["model_state"])
        else:
            self.model.module.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer_state"])

    def train_one_epoch(self, epoch):
        tr_time = 0
        tr_loss = []
        for i, (input, target, _) in enumerate(self.train_dataloader):
            tr_start = timeit.default_timer()
            input, target = input.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(input)
            loss = self.loss_obj(output, target)
            loss.backward()
            self.optimizer.step()
            if self.conn.isdistributed:
                tr_loss.append(
                    all_reduce_scalar(loss, self.device, op=dist.ReduceOp.AVG)
                )
            else:
                tr_loss.append(loss.item())
            tr_end = timeit.default_timer()
            tr_time += tr_end - tr_start
            if ismain() and (i == 0 or (i + 1) % self.print_rate == 0):
                print(
                    "        [%d, %5d] | train loss: %1.2e | lr: %.3e"
                    % (
                        epoch + 1,
                        i + 1,
                        loss.item(),
                        self.optimizer.param_groups[0]["lr"],
                    )
                )
            self.lr_scheduler.step_update(epoch * len(self.train_dataloader) + i)
        logs = {"loss": np.mean(tr_loss)}
        if ismain():
            print(
                "    Train Epoch:    %5d | time: %8.3fs | avg loss: %1.2e"
                % (
                    epoch + 1,
                    tr_time,
                    np.mean(tr_loss),
                )
            )
        return tr_time, logs

    def valid_weighted_mse(self, output, target, weight):
        weight = weight[None, :, None, None]
        wmse = (weight * (output - target) ** 2).mean()
        return wmse

    def validate_one_epoch(self, epoch):
        val_time = 0
        val_loss = []
        val_wmse = []
        with torch.no_grad():
            for i, (input, target, _) in enumerate(self.val_dataloader):
                val_start = timeit.default_timer()
                input, target = input.to(self.device), target.to(self.device)
                output = self.model(input)
                loss = self.loss_obj(output, target)
                weighted_mse = self.valid_weighted_mse(
                    output, target, torch.tensor([1, 0, 0, 0, 0], device=self.device)
                )
                if self.conn.isdistributed:
                    val_loss.append(
                        all_reduce_scalar(loss, self.device, op=dist.ReduceOp.AVG)
                    )
                    val_wmse.append(
                        all_reduce_scalar(
                            weighted_mse, self.device, op=dist.ReduceOp.AVG
                        )
                    )
                else:
                    val_loss.append(loss.item())
                    val_wmse.append(weighted_mse.item())
                val_end = timeit.default_timer()
                val_time += val_end - val_start
                if ismain() and (i == 0 or (i + 1) % self.print_rate == 0):
                    print(
                        "        [%d, %5d] |   val loss: %1.2e"
                        % (epoch + 1, i + 1, loss.item())
                    )
        logs = {"val_loss": np.mean(val_loss), "val_wmse": np.mean(val_wmse)}
        if ismain():
            print(
                "    Validate Epoch: %5d | time: %8.3fs | avg loss: %1.2e | avg wmse: %1.2e"
                % (epoch + 1, val_time, np.mean(val_loss), np.mean(val_wmse))
            )
        return val_time, logs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
    args = parser.parse_args()

    with open(os.path.abspath(args.yaml_config)) as stream:
        yaml = YAML()
        config = yaml.load(stream)
    tr = trainer(config, args)
    tr.train()
