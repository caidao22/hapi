import torch
import torch.nn as nn
import timeit
import numpy as np
import argparse
import os
from distributed import DistributedSetup, ismain, all_gather_varlen
import xarray as xr
from config_utils import load_yaml_config, normalize_variable_config, parse_splits, validate_variable_config

# from swin_transformer_v2 import SwinTransformerV2
from dataloader import get_test_dataloader
from input_data import load_input_data
from models.swin_transformer_v2 import SwinTransformerV2
from loss import build_loss

torch.manual_seed(10)  # for reproducibility
from train import trainer


class inference(trainer):
    def __init__(self, config, args):
        self.config = config
        self.args = args
        self.conn = DistributedSetup()
        self.device = self.conn.device
        self.num_static = config.get("num_static", 0)
        self.num_forcing = config.get("num_forcing", 0)
        self.num_prognostic = config.get("num_prognostic", len(config["in_variables"]) - self.num_forcing - self.num_static)
        self.out_variables = config["in_variables"][:self.num_prognostic]
        splits = parse_splits(config)
        self.test_range = splits["test_range"]
        bundle = load_input_data(
            config, date_range=self.test_range, device=self.device
        )
        data_array = bundle.data_array
        static_fields = bundle.static_fields
        self.grid_size = bundle.grid_size
        self.masks = torch.from_numpy(bundle.masks).to(device=self.device)
        date = bundle.dates
        self.lat = bundle.lat
        self.lon = bundle.lon
        print(
            "finished loading data from ",
            date[0].astype("datetime64[h]"),
            "to ",
            date[-1].astype("datetime64[h]"),
        )
        # set up normalization method for each variable
        custom_norm = config.get("custom_norm") or []
        self.history_size = config.get("history_size", 2)
        self.test_dataloader = get_test_dataloader(
            config["batch_size"],
            data_array,
            num_prognostic=self.num_prognostic,
            num_forcing=self.num_forcing,
            static_fields=static_fields if self.num_static > 0 else None,
            custom_norm=custom_norm,
            device=self.device,
            history_size=self.history_size,
            masks=self.masks.to("cpu"),
            steps=config["steps"],
            dt=config[
                "inference_dt"
            ],  # 3 corresponds to 6hr interval for 2-hourly data; 1 corresponds to 24hr interval for daily data
            dates=date,
            stats_path=f"{config['inputdir']}/normalization_stats.npz",
            variables=bundle.variables,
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

    def predict(self, output_path=None):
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
                # keep all prognostic variables at the final rollout step
                pred_list.append(output[:, -1, :, :, :])
                target_list.append(target[:, -1, :self.num_prognostic, :, :])
                idx_list.append(index[:, -1])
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
                pred_sorted = pred[order].cpu().numpy()
                target_sorted = target[order].cpu().numpy()
                dates = self.test_dataloader.dataset.dates[idx_sorted]
                print("Time elapsed: %8.3f sec" % (pred_end - pred_start))
                data_vars = {}
                for k, name in enumerate(self.out_variables):
                    data_vars[f"{name}_pred"] = (("TIME", "LAT", "LON"), pred_sorted[:, k])
                    data_vars[f"{name}_target"] = (("TIME", "LAT", "LON"), target_sorted[:, k])
                ds = xr.Dataset(
                    data_vars=data_vars,
                    coords={"TIME": dates, "LAT": self.lat, "LON": self.lon},
                )
                encoding = {
                    var: {"zlib": True, "complevel": 4, "_FillValue": np.nan}
                    for var in ds.data_vars
                }
                if output_path is None:
                    output_path = os.path.join(self.config.get("outdir", "."), "inference_output.nc")
                os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
                ds.to_netcdf(output_path, encoding=encoding)
                print(f"saved inference output to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
    args = parser.parse_args()

    config = load_yaml_config(args.yaml_config)
    config = normalize_variable_config(config)
    config = validate_variable_config(config)
    infer = inference(config, args)
    infer.predict()
