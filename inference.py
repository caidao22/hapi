import torch
import torch.nn as nn
import timeit
import numpy as np
import shutil
import argparse
from ruamel.yaml import YAML
import os
from distributed import DistributedSetup, ismain, islocalmain, barrier, all_reduce_scalar, all_gather_varlen
import xarray as xr

# from dataloader import get_dataloaders
# from swin_transformer_v2 import SwinTransformerV2
from dataloader import get_dataloaders
from models.swin_transformer_v2 import SwinTransformerV2

torch.manual_seed(10)  # for reproducibility
from train import trainer


class inference(trainer):
    def __init__(self, config, args, data_percentage_range=(90, 100)):
        """
        data_percentage_range: [0,100] corresponds to all the data; [0,50] the first half; [50, 100] the second half
        """
        self.config = config
        self.args = args
        self.conn = DistributedSetup()
        self.device = self.conn.device
        load_variables = config["in_variables"]
        # load the data array from npy files
        fv = np.load(
            f"{config['inputdir']}/{load_variables[0]}_{config['step_interval_tag']}_{config['years']}.npy",
            mmap_mode="r",
        )
        # read shape without loading the file
        fvshape = list(fv.shape)
        self.grid_size = (fvshape[-2], fvshape[-1])
        start_idx, end_idx = [fvshape[0] * i // 100 for i in data_percentage_range]
        fvshape[0] = end_idx - start_idx
        if "mmapdir" in config and os.path.isdir(config["mmapdir"]):
            # when using mmap, only one process from each node needs to write into the file
            if islocalmain():
                for var in load_variables:
                    src_file = f"{config['inputdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy"
                    dst_file = f"{config['mmapdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy"
                    if not os.path.exists(dst_file):
                        shutil.copy(src_file, dst_file)
                    else:
                        src_size = os.path.getsize(src_file)
                        dst_size = os.path.getsize(dst_file)
                        if dst_size != src_size:
                            shutil.copy(src_file, dst_file)
            dummy = all_reduce_scalar(
                0, self.device
            )  # barrier() does not work as expected, using all_reduce as a workaround
            barrier(self.device)
            data_array = []
            for var in load_variables:
                onevar = np.load(
                    f"{config['mmapdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy",
                    mmap_mode="r",
                )
                data_array.append(onevar[start_idx:end_idx])
        else:
            data_array = np.empty([len(load_variables), *fvshape], dtype=np.float32)
            for k, var in enumerate(load_variables):
                fv = np.load(
                    f"{config['inputdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy",
                    mmap_mode="r",
                )
                fv = fv[start_idx:end_idx]
                data_array[k, :] = fv[:]
                print("done loading", load_variables[k])
        masks = np.empty([len(load_variables), fvshape[-2], fvshape[-1]], dtype=bool)
        for k in range(len(load_variables)):
            masks[k] = np.all(data_array[k][:] == 0, axis=0)
        masks = np.invert(masks)
        self.masks = torch.from_numpy(masks).to(device=self.device)
        # add meta data
        date = np.load(
            f"{config['inputdir']}/date_{config['step_interval_tag']}_{config['years']}.npy"
        )
        date = date[start_idx:end_idx]
        self.lat = np.load(
            f"{config['inputdir']}/lat_{config['step_interval_tag']}_{config['years']}.npy"
        )
        self.lon = np.load(
            f"{config['inputdir']}/lon_{config['step_interval_tag']}_{config['years']}.npy"
        )
        print(
            "finished loading data from ",
            date[0].astype("datetime64[h]"),
            "to ",
            date[-1].astype("datetime64[h]"),
        )
        # set up normalization method for each variable
        if "custom_norm" in config and config["custom_norm"]:
            custom_norm = config["custom_norm"]
        else:
            custom_norm = []
        if "history_size" in config:
            self.history_size = config["history_size"]
        else:
            self.history_size = 2
        _, self.test_dataloader, _, _ = get_dataloaders(
            config["batch_size"],
            data_array,
            in_channels=[*range(len(config["in_variables"]))],
            out_channels=[*range(len(config["out_variables"]))],
            custom_norm=custom_norm,
            device=self.device,
            # split=(1, 0), # put all data into the train_loader (the first arg returned)
            split=(0.9, 0.1),  # same as training
            history_size=self.history_size,
            masks=self.masks.to("cpu"),
            steps=config["steps"],
            dt=config[
                "inference_dt"
            ],  # 3 corresponds to 6hr interval for 2-hourly data; 1 corresponds to 24hr interval for daily data
            dates=date,
            compute_stats=False,
            stats_path=f"{config['inputdir']}/normalization_stats.npz",  # load stats saved during training
        )
        print(
            "finished creating test dataset for the time from",
            self.test_dataloader.dataset.dates[0].astype("datetime64[h]"),
            "to ",
            self.test_dataloader.dataset.dates[-1].astype("datetime64[h]"),
        )
        if "loss_weights" in config:
            self.weight = torch.tensor(config["loss_weights"], device=self.device)
            self.num_forcing = (
                len(config["loss_weights"])
                - np.nonzero(config["loss_weights"])[0][-1]
                - 1
            )  # number of forcing variables at the end
        else:
            self.weight = torch.tensor(
                [1] + [0] * (len(config["out_variables"]) - 1), device=self.device
            )
            self.num_forcing = len(config["out_variables"]) - 1
        self.loss_step_decay = None
        if "loss_step_decay" in config:
            self.loss_step_decay = torch.tensor(
                [config["loss_step_decay"] ** i for i in range(config["steps"])],
                device=self.device,
            )
        if self.config["loss"] == "l1_per_var":
            self.criterion = nn.L1Loss(reduction="none")
        if self.config["loss"] == "l1":
            self.criterion = nn.L1Loss()
        if self.config["loss"] == "wmse":
            self.criterion = self.weighted_mse
        if self.config["loss"] == "wmae":
            self.criterion = self.weighted_mae
        self.model = self.get_model()
        self.restore_checkpoint(
            load_best=True, filepath=self.config["outdir"], modelonly=True
        )
        print("finished loading checkpoint")
        self.model.eval()

    def predict(self):
        pred_time = 0
        pred_loss = []
        idx_list = []
        pred_list = []
        target_list = []
        with torch.no_grad():
            pred_start = timeit.default_timer()
            for i, (input, target, index) in enumerate(self.test_dataloader):
                print(index)
                input, target = input.to(self.device), target.to(self.device)
                for j in range(self.config["steps"]):  # multistep rollout
                    output = self.model(input)  # input [B T C H W]
                    if self.masks is not None:
                        output = output * self.masks[: output.shape[-3]]
                    if (
                        self.test_dataloader.dataset.nonzeromins is not None
                    ):  # denoising
                        for k in range(output.shape[-3] - self.num_forcing):
                            nzmin, center, scale = (
                                self.test_dataloader.dataset.nonzeromins[k].to(
                                    self.device
                                ),
                                self.test_dataloader.dataset.centers[k].to(self.device),
                                self.test_dataloader.dataset.scales[k].to(self.device),
                            )
                            if nzmin > 0:
                                scaled_threshold = (nzmin - center) / scale
                                kvar = output[..., k, :, :]
                                kvar = torch.where(
                                    kvar < 0.5 * scaled_threshold, -center / scale, kvar
                                )
                                output[..., k, :, :] = kvar
                    input = torch.cat(
                        (input[:, 1:], input[:, 0:1]), dim=1
                    )  # shift the input
                    input[:, -1, : output.shape[-3] - self.num_forcing] = output[
                        :, 0, : output.shape[-3] - self.num_forcing
                    ]  # exclude forcing variable, which are assumed to be the last variables
                pred_list.append(output[:, -1, 0, :, :])  # get only the last one
                target_list.append(target[:, -1, 0, :, :])
                idx_list.append(index[:, -1])  # get only the last one
            pred_end = timeit.default_timer()
            idx = torch.cat(idx_list, dim=0)
            pred = torch.cat(pred_list, dim=0)
            target = torch.cat(target_list, dim=0)
            if self.conn.isdistributed:
                idx_all = all_gather_varlen(idx, device=self.device)
                pred_all = all_gather_varlen(pred, device=self.device)
                target_all = all_gather_varlen(target, device=self.device)
                idx = torch.cat(idx_all)
                pred = torch.cat(pred_all)
                target = torch.cat(target_all)
            if ismain():
                idx_sorted, order = torch.sort(idx)
                pred_sorted = pred[order]
                target_sorted = target[order]
                dates = self.test_dataloader.dataset.dates[idx_sorted]
                print("Time elapsed: %8.3f sec" % (pred_end - pred_start))
                lon = np.arange(-125, -67.4, 0.1)
                lat = np.arange(50, 24.4, -0.1)
                data_array = xr.DataArray(
                    pred_sorted.cpu().numpy(),
                    dims=("TIME", "LAT", "LON"),
                    coords={
                        "TIME": dates,
                        "LAT": lat,
                        "LON": lon,
                    },
                    name="river_discharge",
                )
                data_array.to_netcdf("river_discharge_pred.nc")
                data_array = xr.DataArray(
                    target_sorted.cpu().numpy(),
                    dims=("TIME", "LAT", "LON"),
                    coords={
                        "TIME": dates,
                        "LAT": lat,
                        "LON": lon,
                    },
                    name="river_discharge",
                )
                data_array.to_netcdf("river_discharge_target.nc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
    args = parser.parse_args()

    with open(os.path.abspath(args.yaml_config)) as stream:
        yaml = YAML()
        config = yaml.load(stream)
    infer = inference(config, args)
    infer.predict()
