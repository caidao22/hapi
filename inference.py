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
from config_utils import normalize_variable_config, validate_variable_config

# from dataloader import get_dataloaders
# from swin_transformer_v2 import SwinTransformerV2
from dataloader import get_dataloaders
from models.swin_transformer_v2 import SwinTransformerV2
from loss import build_loss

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
        self.num_static = config.get("num_static", 0)
        self.num_forcing = config.get("num_forcing", 0)
        self.num_prognostic = config.get("num_prognostic", len(config["in_variables"]) - self.num_forcing - self.num_static)
        self.out_variables = config["in_variables"][:self.num_prognostic]
        load_variables = config["in_variables"]
        num_dynamic = len(load_variables) - self.num_static
        dynamic_variables = load_variables[:num_dynamic]
        static_variables = load_variables[num_dynamic:]
        # load the data array from npy files
        fv = np.load(
            f"{config['inputdir']}/{dynamic_variables[0]}_{config['step_interval_tag']}_{config['date_range']}.npy",
            mmap_mode="r",
        )
        # read shape without loading the file
        fvshape = list(fv.shape)
        self.grid_size = (fvshape[-2], fvshape[-1])
        start_idx, end_idx = [fvshape[0] * i // 100 for i in data_percentage_range]
        fvshape[0] = end_idx - start_idx
        # Load static fields as 2D (H, W) arrays
        static_fields = []
        for var in static_variables:
            sf = np.load(
                f"{config['inputdir']}/{var}_{config['step_interval_tag']}_{config['date_range']}.npy",
                mmap_mode="r",
            )
            # Support both old tiled (T, H, W) and new 2D (H, W) format
            if sf.ndim == 3:
                sf = sf[0]
            static_fields.append(sf)
        # Load dynamic variables
        if "mmapdir" in config and os.path.isdir(config["mmapdir"]):
            # when using mmap, only one process from each node needs to write into the file
            if islocalmain():
                for var in dynamic_variables:
                    src_file = f"{config['inputdir']}/{var}_{config['step_interval_tag']}_{config['date_range']}.npy"
                    dst_file = f"{config['mmapdir']}/{var}_{config['step_interval_tag']}_{config['date_range']}.npy"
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
            for var in dynamic_variables:
                onevar = np.load(
                    f"{config['mmapdir']}/{var}_{config['step_interval_tag']}_{config['date_range']}.npy",
                    mmap_mode="r",
                )
                data_array.append(onevar[start_idx:end_idx])
        else:
            data_array = np.empty([num_dynamic, *fvshape], dtype=np.float32)
            for k, var in enumerate(dynamic_variables):
                fv = np.load(
                    f"{config['inputdir']}/{var}_{config['step_interval_tag']}_{config['date_range']}.npy",
                    mmap_mode="r",
                )
                fv = fv[start_idx:end_idx]
                data_array[k, :] = fv[:]
                print("done loading", dynamic_variables[k])
        # set up mask on every process
        masks = np.empty([len(load_variables), fvshape[-2], fvshape[-1]], dtype=bool)
        for k in range(num_dynamic):
            masks[k] = np.all(data_array[k][:] == 0, axis=0)
        for k, sf in enumerate(static_fields):
            masks[num_dynamic + k] = (sf == 0)
        masks = np.invert(masks)
        self.masks = torch.from_numpy(masks).to(device=self.device)
        # add meta data
        date = np.load(
            f"{config['inputdir']}/date_{config['step_interval_tag']}_{config['date_range']}.npy"
        )
        date = date[start_idx:end_idx]
        self.lat = np.load(
            f"{config['inputdir']}/lat_{config['step_interval_tag']}_{config['date_range']}.npy"
        )
        self.lon = np.load(
            f"{config['inputdir']}/lon_{config['step_interval_tag']}_{config['date_range']}.npy"
        )
        print(
            "finished loading data from ",
            date[0].astype("datetime64[h]"),
            "to ",
            date[-1].astype("datetime64[h]"),
        )
        # set up normalization method for each variable
        custom_norm = config.get("custom_norm") or []
        self.history_size = config.get("history_size", 2)
        self.test_dataloader, _, _, _ = get_dataloaders(
            config["batch_size"],
            data_array,
            num_prognostic=self.num_prognostic,
            num_forcing=self.num_forcing,
            static_fields=static_fields if self.num_static > 0 else None,
            custom_norm=custom_norm,
            device=self.device,
            split=(1, 0),  # put all loaded data into the test loader
            history_size=self.history_size,
            masks=self.masks.to("cpu"),
            steps=config["steps"],
            dt=config[
                "inference_dt"
            ],  # 3 corresponds to 6hr interval for 2-hourly data; 1 corresponds to 24hr interval for daily data
            dates=date,
            stats_path=f"{config['inputdir']}/normalization_stats.npz",  # load stats saved during training
            num_workers=0,
        )
        print(
            "finished creating test dataset for the time from",
            self.test_dataloader.dataset.dates[0].astype("datetime64[h]"),
            "to ",
            self.test_dataloader.dataset.dates[-1].astype("datetime64[h]"),
        )
        self.criterion, self.loss_params = build_loss(config, self.device)
        # validation metric (weighted MSE) — prognostic variables only
        pw = config.get("prior_weights")
        self._val_weight = torch.tensor(pw, device=self.device) if pw else torch.ones(self.num_prognostic, device=self.device)
        # Precompute denoising thresholds for vectorized application
        self._denoise_mask = None
        ds = self.test_dataloader.dataset
        if ds.nonzeromins is not None:
            nzmins = ds.nonzeromins[:self.num_prognostic]
            centers = ds.centers[:self.num_prognostic]
            scales = ds.scales[:self.num_prognostic]
            denoise_mask = nzmins > 0
            if denoise_mask.any():
                self._denoise_mask = denoise_mask.to(self.device).view(1, 1, -1, 1, 1)
                self._denoise_threshold = (0.5 * (nzmins - centers) / scales).to(self.device).view(1, 1, -1, 1, 1)
                self._denoise_fill = (-centers / scales).to(self.device).view(1, 1, -1, 1, 1)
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
                        output = output * self.masks[:self.num_prognostic]
                    # Denoise before feeding back into the next rollout step
                    if self._denoise_mask is not None:
                        output = torch.where(
                            self._denoise_mask & (output < self._denoise_threshold),
                            self._denoise_fill, output
                        )
                    input = torch.cat(
                        (input[:, 1:], input[:, 0:1]), dim=1
                    )  # shift the input
                    input[:, -1, :self.num_prognostic] = output[:, 0]
                    if self.num_forcing > 0:
                        input[:, -1, self.num_prognostic:self.num_prognostic + self.num_forcing] = target[:, j, self.num_prognostic:]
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
    config = normalize_variable_config(config)
    config = validate_variable_config(config)
    infer = inference(config, args)
    infer.predict()
