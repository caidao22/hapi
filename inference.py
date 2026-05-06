import torch
import torch.nn as nn
import torch.distributed as dist
import timeit
import csv
import numpy as np
import argparse
import os
from distributed import DistributedSetup, ismain, all_gather_varlen
import xarray as xr
from config_utils import load_yaml_config, normalize_variable_config, parse_splits, validate_variable_config

DEFAULT_RETURN_PERIODS = (1.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
DEFAULT_THRESHOLD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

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
            dt=config.get(
                "inference_dt", 1
            ),  # 3 corresponds to 6hr interval for 2-hourly data; 1 corresponds to 24hr interval for daily data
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
        n_batches = len(self.test_dataloader)
        log_every = max(1, n_batches // 50)
        if ismain():
            print(f"predicting {n_batches} batches ({self.config['steps']}-step rollout)...", flush=True)
        with torch.no_grad():
            pred_start = timeit.default_timer()
            for i, (input, target, index) in enumerate(self.test_dataloader):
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
                if ismain() and ((i + 1) % log_every == 0 or i + 1 == n_batches):
                    elapsed = timeit.default_timer() - pred_start
                    rate = (i + 1) / max(elapsed, 1e-6)
                    eta = (n_batches - i - 1) / max(rate, 1e-6)
                    print(
                        f"  [{i+1:>5}/{n_batches}] {100*(i+1)/n_batches:5.1f}% "
                        f"elapsed {elapsed:6.1f}s  rate {rate:5.2f} batch/s  eta {eta:6.1f}s",
                        flush=True,
                    )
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


    # ------------------------------------------------------------------
    # Evaluation: threshold-based event metrics + continuous metrics
    # ------------------------------------------------------------------
    def _resolve_discharge_index(self):
        """Locate the prognostic channel that holds river discharge."""
        for i, name in enumerate(self.out_variables):
            if "discharge" in name.lower():
                return i
        raise ValueError(
            f"No discharge variable found in prognostic outputs: {self.out_variables}"
        )

    def _load_flood_thresholds(self, return_periods, threshold_dir):
        """Return torch tensor (n_rp, H, W) of physical-unit return-level thresholds
        aligned to the model grid. NaN cells are filled with +inf so an event
        can never trigger on them.
        """
        H, W = len(self.lat), len(self.lon)
        out = np.full((len(return_periods), H, W), np.inf, dtype=np.float32)
        for k, rp in enumerate(return_periods):
            path = os.path.join(threshold_dir, f"flood_threshold_glofas_v4_rl_{rp}.nc")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing threshold file: {path}")
            ds = xr.open_dataset(path)
            var = f"rl_{rp}"
            sub = ds[var].sel(
                lat=xr.DataArray(self.lat, dims="lat"),
                lon=xr.DataArray(self.lon, dims="lon"),
                method="nearest",
                tolerance=0.01,
            )
            arr = sub.values.astype(np.float32)
            arr = np.where(np.isfinite(arr), arr, np.inf)
            out[k] = arr
            ds.close()
        return torch.from_numpy(out).to(self.device)

    def evaluate(
        self,
        output_path=None,
        return_periods=DEFAULT_RETURN_PERIODS,
        threshold_dir=DEFAULT_THRESHOLD_DIR,
    ):
        """Stream the test set through the model and report per-lead-time
        categorical (F1/POD/FAR/CSI per return period) and continuous
        (RMSE/MAE/NSE/KGE) metrics on physical-unit river discharge for both
        the model and a persistence baseline (carry-forward of the last
        observed discharge frame).
        """
        d_idx = self._resolve_discharge_index()
        d_slice = slice(d_idx, d_idx + 1)
        steps = self.config["steps"]
        n_rp = len(return_periods)

        thresholds = self._load_flood_thresholds(return_periods, threshold_dir)  # (n_rp, H, W)
        valid_mask = self.masks[d_idx].bool()  # (H, W)
        n_valid_per_sample = int(valid_mask.sum().item())
        if n_valid_per_sample == 0:
            raise RuntimeError("Discharge mask has zero valid pixels.")

        sources = ("model", "persistence")

        def _make_accumulators():
            return {
                "tp": torch.zeros(steps, n_rp, dtype=torch.int64, device=self.device),
                "fp": torch.zeros(steps, n_rp, dtype=torch.int64, device=self.device),
                "fn": torch.zeros(steps, n_rp, dtype=torch.int64, device=self.device),
                "tn": torch.zeros(steps, n_rp, dtype=torch.int64, device=self.device),
                "sum_p": torch.zeros(steps, dtype=torch.float64, device=self.device),
                "sum_t": torch.zeros(steps, dtype=torch.float64, device=self.device),
                "sum_pp": torch.zeros(steps, dtype=torch.float64, device=self.device),
                "sum_tt": torch.zeros(steps, dtype=torch.float64, device=self.device),
                "sum_pt": torch.zeros(steps, dtype=torch.float64, device=self.device),
                "sum_abs": torch.zeros(steps, dtype=torch.float64, device=self.device),
                "sum_sq": torch.zeros(steps, dtype=torch.float64, device=self.device),
                "n_cells": torch.zeros(steps, dtype=torch.int64, device=self.device),
            }

        acc = {s: _make_accumulators() for s in sources}

        ds_dataset = self.test_dataloader.dataset
        m2 = valid_mask  # (H, W)
        m4 = valid_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W) for broadcasting

        def _accumulate(a, j, pred_phys, tgt_phys):
            pred_m = pred_phys * m2
            tgt_m = tgt_phys * m2
            diff_m = (pred_phys - tgt_phys) * m2
            a["sum_p"][j] += pred_m.sum(dtype=torch.float64)
            a["sum_t"][j] += tgt_m.sum(dtype=torch.float64)
            a["sum_pp"][j] += (pred_m * pred_m).sum(dtype=torch.float64)
            a["sum_tt"][j] += (tgt_m * tgt_m).sum(dtype=torch.float64)
            a["sum_pt"][j] += (pred_m * tgt_m).sum(dtype=torch.float64)
            a["sum_abs"][j] += diff_m.abs().sum(dtype=torch.float64)
            a["sum_sq"][j] += (diff_m * diff_m).sum(dtype=torch.float64)
            a["n_cells"][j] += pred_phys.shape[0] * n_valid_per_sample

            pred_ev = pred_phys.unsqueeze(1) >= thresholds.unsqueeze(0)  # (B, n_rp, H, W)
            tgt_ev = tgt_phys.unsqueeze(1) >= thresholds.unsqueeze(0)
            a["tp"][j] += (pred_ev & tgt_ev & m4).sum(dim=(0, 2, 3))
            a["fp"][j] += (pred_ev & ~tgt_ev & m4).sum(dim=(0, 2, 3))
            a["fn"][j] += (~pred_ev & tgt_ev & m4).sum(dim=(0, 2, 3))
            a["tn"][j] += (~pred_ev & ~tgt_ev & m4).sum(dim=(0, 2, 3))

        eval_start = timeit.default_timer()
        n_batches = len(self.test_dataloader)
        log_every = max(1, n_batches // 50)
        if ismain():
            print(f"evaluating {n_batches} batches ({steps}-step rollout)...", flush=True)
        with torch.no_grad():
            for bi, (input, target, _) in enumerate(self.test_dataloader):
                input, target = input.to(self.device), target.to(self.device)
                # Persistence baseline: last observed discharge frame at time t,
                # reused as the prediction for every lead.
                pers_norm = input[:, -1, d_idx : d_idx + 1].clone()  # (B, 1, H, W)
                pers_phys = ds_dataset._custom_denormalize(pers_norm, d_slice)[:, 0]
                for j in range(steps):
                    output = self.model(input)  # (B, 1, C, H, W)
                    if self.masks is not None:
                        output = output * self.masks[: self.num_prognostic]
                    if self._denoise_mask is not None:
                        output = torch.where(
                            self._denoise_mask & (output < self._denoise_threshold),
                            self._denoise_fill,
                            output,
                        )

                    pred_norm = output[:, 0, d_idx : d_idx + 1]   # (B, 1, H, W)
                    tgt_norm = target[:, j, d_idx : d_idx + 1]    # (B, 1, H, W)
                    pred_phys = ds_dataset._custom_denormalize(pred_norm, d_slice)[:, 0]
                    tgt_phys = ds_dataset._custom_denormalize(tgt_norm, d_slice)[:, 0]

                    _accumulate(acc["model"], j, pred_phys, tgt_phys)
                    _accumulate(acc["persistence"], j, pers_phys, tgt_phys)

                    # advance rollout
                    input = torch.cat((input[:, 1:], input[:, 0:1]), dim=1)
                    input[:, -1, : self.num_prognostic] = output[:, 0]
                    if self.num_forcing > 0:
                        input[:, -1, self.num_prognostic : self.num_prognostic + self.num_forcing] = target[
                            :, j, self.num_prognostic :
                        ]

                if ismain() and ((bi + 1) % log_every == 0 or bi + 1 == n_batches):
                    elapsed = timeit.default_timer() - eval_start
                    rate = (bi + 1) / max(elapsed, 1e-6)
                    eta = (n_batches - bi - 1) / max(rate, 1e-6)
                    print(
                        f"  [{bi+1:>5}/{n_batches}] {100*(bi+1)/n_batches:5.1f}% "
                        f"elapsed {elapsed:6.1f}s  rate {rate:5.2f} batch/s  eta {eta:6.1f}s",
                        flush=True,
                    )

        # reduce across ranks
        if self.conn.isdistributed:
            for a in acc.values():
                for t in a.values():
                    dist.all_reduce(t, op=dist.ReduceOp.SUM)

        eval_end = timeit.default_timer()

        if not ismain():
            return None

        def _derive_metrics(a):
            n = a["n_cells"].to(torch.float64).clamp(min=1)
            rmse = torch.sqrt(a["sum_sq"] / n)
            mae = a["sum_abs"] / n
            nse = 1.0 - a["sum_sq"] / (a["sum_tt"] - a["sum_t"] * a["sum_t"] / n).clamp(min=1e-12)
            mean_p = a["sum_p"] / n
            mean_t = a["sum_t"] / n
            std_p = torch.sqrt((a["sum_pp"] - a["sum_p"] * a["sum_p"] / n).clamp(min=0) / n)
            std_t = torch.sqrt((a["sum_tt"] - a["sum_t"] * a["sum_t"] / n).clamp(min=0) / n)
            cov = (a["sum_pt"] - a["sum_p"] * a["sum_t"] / n) / n
            r = cov / (std_p * std_t).clamp(min=1e-12)
            alpha = std_p / std_t.clamp(min=1e-12)
            beta = mean_p / mean_t.clamp(min=1e-12)
            kge = 1.0 - torch.sqrt(((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2).clamp(min=0))

            tp_f = a["tp"].to(torch.float64)
            fp_f = a["fp"].to(torch.float64)
            fn_f = a["fn"].to(torch.float64)
            denom = lambda x: x.clamp(min=1)
            precision = tp_f / denom(tp_f + fp_f)
            recall = tp_f / denom(tp_f + fn_f)            # POD
            far = fp_f / denom(tp_f + fp_f)
            f1 = 2 * precision * recall / denom(precision + recall)
            csi = tp_f / denom(tp_f + fp_f + fn_f)
            return {
                "rmse": rmse, "mae": mae, "nse": nse, "kge": kge,
                "f1": f1, "pod": recall, "far": far, "csi": csi,
                "tp": a["tp"], "fp": a["fp"], "fn": a["fn"], "tn": a["tn"],
            }

        metrics = {s: _derive_metrics(acc[s]) for s in sources}

        # ---- print ----
        elapsed = eval_end - eval_start
        print(f"\n=== Evaluation summary (elapsed: {elapsed:.1f}s, valid pixels/sample: {n_valid_per_sample}) ===")
        print("\nContinuous metrics on river discharge (physical units):")
        print(f"{'source':>12} {'lead':>5} {'RMSE':>12} {'MAE':>12} {'NSE':>10} {'KGE':>10}")
        for s in sources:
            m = metrics[s]
            for j in range(steps):
                print(f"{s:>12} {j+1:>5} {m['rmse'][j].item():>12.4f} {m['mae'][j].item():>12.4f} "
                      f"{m['nse'][j].item():>10.4f} {m['kge'][j].item():>10.4f}")

        print("\nCategorical metrics by return period (pooled over CONUS pixels):")
        for j in range(steps):
            print(f"\n  lead_time = {j+1} day(s)")
            print(f"  {'source':>12} {'RP(yr)':>8} {'F1':>8} {'POD':>8} {'FAR':>8} {'CSI':>8} {'TP':>10} {'FP':>10} {'FN':>10}")
            for s in sources:
                m = metrics[s]
                for k, rp in enumerate(return_periods):
                    print(
                        f"  {s:>12} {rp:>8.1f} {m['f1'][j,k].item():>8.4f} {m['pod'][j,k].item():>8.4f} "
                        f"{m['far'][j,k].item():>8.4f} {m['csi'][j,k].item():>8.4f} "
                        f"{int(m['tp'][j,k].item()):>10d} {int(m['fp'][j,k].item()):>10d} {int(m['fn'][j,k].item()):>10d}"
                    )

        # ---- CSV ----
        if output_path is None:
            output_path = os.path.join(self.config.get("outdir", "."), "evaluation_metrics.csv")
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source", "lead_time", "return_period", "metric", "value"])
            for s in sources:
                m = metrics[s]
                for j in range(steps):
                    lt = j + 1
                    w.writerow([s, lt, "", "RMSE", f"{m['rmse'][j].item():.6f}"])
                    w.writerow([s, lt, "", "MAE", f"{m['mae'][j].item():.6f}"])
                    w.writerow([s, lt, "", "NSE", f"{m['nse'][j].item():.6f}"])
                    w.writerow([s, lt, "", "KGE", f"{m['kge'][j].item():.6f}"])
                    for k, rp in enumerate(return_periods):
                        w.writerow([s, lt, rp, "F1", f"{m['f1'][j,k].item():.6f}"])
                        w.writerow([s, lt, rp, "POD", f"{m['pod'][j,k].item():.6f}"])
                        w.writerow([s, lt, rp, "FAR", f"{m['far'][j,k].item():.6f}"])
                        w.writerow([s, lt, rp, "CSI", f"{m['csi'][j,k].item():.6f}"])
                        w.writerow([s, lt, rp, "TP", int(m['tp'][j,k].item())])
                        w.writerow([s, lt, rp, "FP", int(m['fp'][j,k].item())])
                        w.writerow([s, lt, rp, "FN", int(m['fn'][j,k].item())])
                        w.writerow([s, lt, rp, "TN", int(m['tn'][j,k].item())])
        print(f"\nsaved evaluation metrics to {output_path}")
        return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
    parser.add_argument("--evaluate", action="store_true",
                        help="Run threshold-based + continuous evaluation (model and persistence baseline) "
                             "instead of saving predictions.")
    parser.add_argument("--predict_and_evaluate", action="store_true",
                        help="Save the predictions NetCDF and then run the evaluation.")
    args = parser.parse_args()

    config = load_yaml_config(args.yaml_config)
    config = normalize_variable_config(config)
    config = validate_variable_config(config)
    infer = inference(config, args)
    if args.evaluate:
        infer.evaluate()
    elif args.predict_and_evaluate:
        infer.predict()
        infer.evaluate()
    else:
        infer.predict()
