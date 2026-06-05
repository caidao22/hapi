import torch
import torch.distributed as dist
import timeit
import csv
import numpy as np
import argparse
import os
from distributed import DistributedSetup, ismain, all_gather_varlen
import xarray as xr
from config_utils import load_yaml_config, normalize_variable_config, parse_test_range, validate_variable_config

DEFAULT_RETURN_PERIODS = (1.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
DEFAULT_GLOFAS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glofas_forcast")
GLOFAS_LEADS_H = (24, 48, 72)


def _load_glofas_forecasts(glofas_dir, lat, lon):
    """Load all GloFAS control forecasts in ``glofas_dir`` for the leads in
    ``GLOFAS_LEADS_H`` and snap them to the model grid.

    Files are named ``glofas_forecast_{YYYYMM}_lt{24|48|72}.grib`` (see
    ``glofas_forcast/download_glofas_forecast.py``). Each file holds one
    calendar month of init dates at one lead. Returns ``(init_dates,
    forecasts)`` where ``init_dates`` is ``(T_init,) datetime64[ns]`` and
    ``forecasts`` is ``(T_init, len(GLOFAS_LEADS_H), H, W) float32`` in m^3/s.
    Returns ``None`` if no files are found for any lead.
    """
    import glob
    import xarray as xr

    per_lead = []
    for lt in GLOFAS_LEADS_H:
        paths = sorted(glob.glob(os.path.join(glofas_dir, f"glofas_forecast_*_lt{lt}.grib")))
        if not paths:
            return None
        monthly = []
        for path in paths:
            ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
            var_name = "dis24" if "dis24" in ds.data_vars else next(iter(ds.data_vars))
            # Reconcile longitude conventions: GloFAS GRIB is typically 0..360
            # while the model grid is -180..180. Without this, sel(...) with
            # tolerance=0.01 raises KeyError ~360° off.
            ds_lon = np.asarray(ds["longitude"].values)
            lon_q = np.asarray(lon, dtype=np.float64)
            ds_is_0_360 = float(ds_lon.max()) > 180.0
            lon_is_0_360 = float(lon_q.max()) > 180.0
            if ds_is_0_360 and not lon_is_0_360:
                # model -180..180 -> 0..360
                lon_q = np.where(lon_q < 0.0, lon_q + 360.0, lon_q)
            elif not ds_is_0_360 and lon_is_0_360:
                # model 0..360 -> -180..180
                lon_q = np.where(lon_q > 180.0, lon_q - 360.0, lon_q)
            sub = ds[var_name].sel(
                latitude=xr.DataArray(lat, dims="lat"),
                longitude=xr.DataArray(lon_q, dims="lon"),
                method="nearest",
                tolerance=0.01,
            )
            arr = np.asarray(sub.values, dtype=np.float32)
            # GloFAS uses NaN as the off-river / out-of-basin fill (oceans,
            # interior dry land). Replace with 0.0 so masked accumulation
            # works — `pred * mask` does NOT sanitize NaN (NaN * 0 = NaN),
            # which silently turns RMSE/MAE/NSE/KGE into NaN downstream.
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            if arr.ndim == 2:
                arr = arr[None]
            init_times = np.atleast_1d(np.asarray(ds["time"].values, dtype="datetime64[ns]"))
            ds.close()
            if arr.shape[0] != init_times.shape[0]:
                raise ValueError(
                    f"{path}: data T={arr.shape[0]} but time coord len={init_times.shape[0]}"
                )
            monthly.append((init_times, arr))
        all_dates = np.concatenate([m[0] for m in monthly])
        all_arrs = np.concatenate([m[1] for m in monthly], axis=0)
        order = np.argsort(all_dates)
        per_lead.append((all_dates[order], all_arrs[order]))

    base_dates = per_lead[0][0]
    for d, _ in per_lead[1:]:
        if not np.array_equal(d, base_dates):
            raise ValueError("GloFAS lead files have mismatched init dates.")
    forecasts = np.stack([p[1] for p in per_lead], axis=1)  # (T_init, n_leads, H, W)
    return base_dates, forecasts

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
        self.test_range = parse_test_range(config)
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
        threshold_dir=None,
        glofas_dir=DEFAULT_GLOFAS_DIR,
        daily_output_path=None,
    ):
        """``threshold_dir`` defaults to ``config['inputdir']`` so the flood
        threshold NetCDFs come from the same dataset folder as the input
        arrays (and are aligned to that grid). ``daily_output_path`` defaults
        to ``daily_discharge.nc`` next to the metrics CSV. Per-day arrays
        are always written."""
        if threshold_dir is None:
            threshold_dir = self.config["inputdir"]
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
        # Evaluate over the per-channel discharge mask (`np.any(arr != 0)`
        # over the dataset). On CONUS this is a strict subset of GloFAS's
        # mask_valid; the difference is always-zero pixels that contribute
        # only TN to F1 but inflate denominators on RMSE/MAE/NSE.
        valid_mask = self.masks[d_idx].bool()
        n_valid_per_sample = int(valid_mask.sum().item())
        if n_valid_per_sample == 0:
            raise RuntimeError("Discharge mask has zero valid pixels.")
        if ismain():
            print(f"  evaluation mask: valid_pixels={n_valid_per_sample}",
                  flush=True)

        # Auto-detect GloFAS control forecasts. If GRIB files are present, add
        # them as a third source aligned by init date to the dataset's frame
        # at index `target_idx[:, 0] - dt` (i.e., the date of input[:, -1]).
        glofas_arr_np = None
        glofas_idx_for_ds_t = None
        n_glofas_leads = 0
        if os.path.isdir(glofas_dir):
            try:
                loaded = _load_glofas_forecasts(glofas_dir, self.lat, self.lon)
            except Exception as e:
                if ismain():
                    print(f"  [glofas] skipping ({type(e).__name__}: {e})", flush=True)
                loaded = None
            if loaded is not None:
                glofas_dates, glofas_arr_np = loaded
                n_glofas_leads = glofas_arr_np.shape[1]
                ds_dates = self.test_dataloader.dataset.dates
                ds_dates_d = ds_dates.astype("datetime64[D]")
                glofas_dates_d = glofas_dates.astype("datetime64[D]")
                date_to_g_idx = {d: i for i, d in enumerate(glofas_dates_d)}
                glofas_idx_for_ds_t = np.array(
                    [date_to_g_idx.get(d, -1) for d in ds_dates_d], dtype=np.int64
                )
                n_matched = int((glofas_idx_for_ds_t >= 0).sum())
                if ismain():
                    print(
                        f"  [glofas] loaded {len(glofas_dates)} init dates, "
                        f"{n_glofas_leads} leads ({list(GLOFAS_LEADS_H[:n_glofas_leads])}h); "
                        f"{n_matched}/{len(ds_dates)} dataset frames covered",
                        flush=True,
                    )
        sources = ("hapi", "persistence") + (("glofas",) if glofas_arr_np is not None else ())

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

        # Per-day arrays (rank-local, moved to CPU per batch to bound GPU mem).
        # daily[s]["idx"]  : list of (n_local,) int64 dataset indices (valid date)
        # daily[s]["lead"] : list of (n_local,) int64 rollout lead (1..steps)
        # daily[s]["arr"]  : list of (n_local, H, W) float32 prediction arrays
        # GloFAS only emits rows for the leads it covers.
        daily = {s: {"idx": [], "lead": [], "arr": []} for s in (sources + ("target",))}

        eval_start = timeit.default_timer()
        n_batches = len(self.test_dataloader)
        log_every = max(1, n_batches // 50)
        if ismain():
            print(f"evaluating {n_batches} batches ({steps}-step rollout)...", flush=True)
            print(f"  valid_pixels_per_sample = {n_valid_per_sample}  "
                  f"(grid = {valid_mask.shape[0]}x{valid_mask.shape[1]} = "
                  f"{valid_mask.numel()} cells)", flush=True)
        dt_dataset = ds_dataset.dt
        with torch.no_grad():
            for bi, (input, target, target_idx) in enumerate(self.test_dataloader):
                input, target = input.to(self.device), target.to(self.device)
                # Persistence baseline: last observed discharge frame at time t,
                # reused as the prediction for every lead.
                pers_norm = input[:, -1, d_idx : d_idx + 1].clone()  # (B, 1, H, W)
                pers_phys = ds_dataset._custom_denormalize(pers_norm, d_slice)[:, 0]

                # GloFAS lookup: align by init date = date of input[:, -1].
                glofas_phys_per_lead = None
                if glofas_arr_np is not None:
                    init_idx_np = (target_idx[:, 0].cpu().numpy() - dt_dataset).astype(np.int64)
                    g_idx = glofas_idx_for_ds_t[init_idx_np]  # (B,) -1 if unmatched
                    if (g_idx >= 0).all():
                        # (B, n_leads, H, W) -> per-lead (B, H, W) on device
                        glofas_b = glofas_arr_np[g_idx]
                        glofas_phys_per_lead = torch.from_numpy(glofas_b).to(self.device)
                if bi == 0 and ismain():
                    pp_valid = pers_phys[:, valid_mask]   # (B, n_valid)
                    pp_zero_frac = (pp_valid == 0).float().mean().item()
                    print(
                        "  [batch 0] pers_phys (within mask): "
                        f"mean={pp_valid.mean().item():.4g}  "
                        f"median={pp_valid.median().item():.4g}  "
                        f"max={pp_valid.max().item():.4g}  "
                        f"zero_frac={pp_zero_frac:.3f}",
                        flush=True,
                    )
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

                    if bi == 0 and ismain():
                        tg_valid = tgt_phys[:, valid_mask]
                        pr_valid = pred_phys[:, valid_mask]
                        print(
                            f"  [batch 0, lead {j+1}] "
                            f"tgt_phys: mean={tg_valid.mean().item():.4g} "
                            f"median={tg_valid.median().item():.4g} "
                            f"max={tg_valid.max().item():.4g}  | "
                            f"pred_phys: mean={pr_valid.mean().item():.4g} "
                            f"median={pr_valid.median().item():.4g} "
                            f"max={pr_valid.max().item():.4g}",
                            flush=True,
                        )

                    _accumulate(acc["hapi"], j, pred_phys, tgt_phys)
                    _accumulate(acc["persistence"], j, pers_phys, tgt_phys)
                    valid_idx_j = target_idx[:, j].cpu().numpy().astype(np.int64)
                    lead_j = np.full(len(valid_idx_j), j + 1, dtype=np.int64)
                    daily["hapi"]["idx"].append(valid_idx_j)
                    daily["hapi"]["lead"].append(lead_j)
                    daily["hapi"]["arr"].append(pred_phys.detach().cpu().numpy().astype(np.float32))
                    daily["persistence"]["idx"].append(valid_idx_j)
                    daily["persistence"]["lead"].append(lead_j)
                    daily["persistence"]["arr"].append(pers_phys.detach().cpu().numpy().astype(np.float32))
                    daily["target"]["idx"].append(valid_idx_j)
                    daily["target"]["lead"].append(lead_j)
                    daily["target"]["arr"].append(tgt_phys.detach().cpu().numpy().astype(np.float32))
                    if glofas_phys_per_lead is not None and j < n_glofas_leads:
                        gph = glofas_phys_per_lead[:, j]
                        if bi == 0 and ismain():
                            gv = gph[:, valid_mask]
                            tg = tgt_phys[:, valid_mask]
                            thr2d = thresholds[0]                         # (H, W)
                            thr = thr2d[valid_mask]                       # (n_valid,)
                            # Broadcast threshold across batch via the 2D form
                            # so the on-grid (h, w) lookups below stay aligned.
                            tgt_ev_v = (tg >= thr).bool()                 # (B, n_valid)
                            gph_ev_v = (gv >= thr).bool()
                            tp_v = (tgt_ev_v & gph_ev_v).sum().item()
                            fn_v = (tgt_ev_v & ~gph_ev_v).sum().item()
                            fp_v = (~tgt_ev_v & gph_ev_v).sum().item()
                            # Top-5 target cells, unraveled back to (batch, h, w)
                            # so we can probe gph and the source numpy array at
                            # the same physical position.
                            tgt2d = tgt_phys                              # (B, H, W)
                            B_, H_, W_ = tgt2d.shape
                            flat_idx = (tgt2d * valid_mask).reshape(-1).topk(5).indices
                            b_idx = (flat_idx // (H_ * W_)).cpu().numpy()
                            hw_flat = (flat_idx % (H_ * W_)).cpu().numpy()
                            h_idx = hw_flat // W_
                            w_idx = hw_flat % W_
                            probes = []
                            for b_, h_, w_ in zip(b_idx, h_idx, w_idx):
                                t_v = tgt2d[b_, h_, w_].item()
                                g_v = gph[b_, h_, w_].item()
                                src_v = float(glofas_arr_np[g_idx[b_], j, h_, w_])
                                thr_v = thr2d[h_, w_].item()
                                probes.append(
                                    f"(b={b_},h={h_},w={w_}) tgt={t_v:.1f} "
                                    f"gph={g_v:.1f} src={src_v:.1f} thr={thr_v:.1f}"
                                )
                            # Where does GloFAS think the discharge mass is?
                            gflat = (gph * valid_mask).reshape(-1).topk(5).indices
                            g_b = (gflat // (H_ * W_)).cpu().numpy()
                            g_hw = (gflat % (H_ * W_)).cpu().numpy()
                            g_h = g_hw // W_
                            g_w = g_hw % W_
                            g_probes = []
                            for b_, h_, w_ in zip(g_b, g_h, g_w):
                                g_probes.append(
                                    f"(b={b_},h={h_},w={w_}) gph={gph[b_,h_,w_].item():.1f} "
                                    f"tgt={tgt2d[b_,h_,w_].item():.1f}"
                                )
                            print(
                                f"  [batch 0, lead {j+1}] glofas vs target (within mask):\n"
                                f"    glofas: mean={gv.mean().item():.4g} med={gv.median().item():.4g} max={gv.max().item():.4g} zero%={float((gv==0).float().mean().item())*100:.1f}\n"
                                f"    target: mean={tg.mean().item():.4g} med={tg.median().item():.4g} max={tg.max().item():.4g} zero%={float((tg==0).float().mean().item())*100:.1f}\n"
                                f"    thresh@RP1.5: mean={thr.mean().item():.4g} med={thr.median().item():.4g} finite%={float(thr.isfinite().float().mean().item())*100:.1f}\n"
                                f"    g_idx[:8]={g_idx[:min(8, len(g_idx))].tolist()}  "
                                f"init_idx[:8]={init_idx_np[:min(8, len(init_idx_np))].tolist()}\n"
                                f"    top-5 tgt cells:\n      "
                                + "\n      ".join(probes) + "\n"
                                f"    top-5 gph cells:\n      "
                                + "\n      ".join(g_probes) + "\n"
                                f"    cell-level events: tgt_ev={int(tgt_ev_v.sum().item())} gfs_ev={int(gph_ev_v.sum().item())} TP={tp_v} FN={fn_v} FP={fp_v}",
                                flush=True,
                            )
                        _accumulate(acc["glofas"], j, gph, tgt_phys)
                        daily["glofas"]["idx"].append(valid_idx_j)
                        daily["glofas"]["lead"].append(lead_j)
                        daily["glofas"]["arr"].append(gph.detach().cpu().numpy().astype(np.float32))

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

        # Gather per-day arrays across ranks BEFORE the rank-0-only return
        # below — all_gather_varlen is a collective and would hang otherwise.
        # Pieces stay on host RAM; rank 0 sorts/dedupes/writes after the
        # metrics block.
        daily_gathered = {}
        for s, d in daily.items():
            if not d["idx"]:
                continue
            idx_local = torch.from_numpy(np.concatenate(d["idx"])).to(self.device)
            lead_local = torch.from_numpy(np.concatenate(d["lead"])).to(self.device)
            arr_local = torch.from_numpy(np.concatenate(d["arr"], axis=0)).to(self.device)
            if self.conn.isdistributed:
                idx_pieces = all_gather_varlen(idx_local, device=self.device)
                lead_pieces = all_gather_varlen(lead_local, device=self.device)
                arr_pieces = all_gather_varlen(arr_local, device=self.device)
                idx_all = torch.cat(idx_pieces).cpu().numpy()
                lead_all = torch.cat(lead_pieces).cpu().numpy()
                arr_all = torch.cat(arr_pieces).cpu().numpy()
            else:
                idx_all = idx_local.cpu().numpy()
                lead_all = lead_local.cpu().numpy()
                arr_all = arr_local.cpu().numpy()
            daily_gathered[s] = (idx_all, lead_all, arr_all)
        # Free the rank-local refs now that pieces have been gathered.
        daily = None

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
            f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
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
        # `acc[s]["n_cells"][j] == 0` means source s has no data at lead j+1
        # (e.g., GloFAS has only 24/48/72h leads). Skip those rows everywhere.
        has_data = {s: [int(acc[s]["n_cells"][j].item()) > 0 for j in range(steps)] for s in sources}
        for s in sources:
            m = metrics[s]
            for j in range(steps):
                if not has_data[s][j]:
                    continue
                print(f"{s:>12} {j+1:>5} {m['rmse'][j].item():>12.4f} {m['mae'][j].item():>12.4f} "
                      f"{m['nse'][j].item():>10.4f} {m['kge'][j].item():>10.4f}")

        print("\nCategorical metrics by return period (pooled over CONUS pixels):")
        for j in range(steps):
            print(f"\n  lead_time = {j+1} day(s)")
            print(f"  {'source':>12} {'RP(yr)':>8} {'F1':>8} {'POD':>8} {'FAR':>8} {'CSI':>8} {'TP':>10} {'FP':>10} {'FN':>10}")
            for s in sources:
                if not has_data[s][j]:
                    continue
                m = metrics[s]
                for k, rp in enumerate(return_periods):
                    print(
                        f"  {s:>12} {rp:>8.1f} {m['f1'][j,k].item():>8.4f} {m['pod'][j,k].item():>8.4f} "
                        f"{m['far'][j,k].item():>8.4f} {m['csi'][j,k].item():>8.4f} "
                        f"{int(m['tp'][j,k].item()):>10d} {int(m['fp'][j,k].item()):>10d} {int(m['fn'][j,k].item()):>10d}"
                    )

        # ---- per-day NetCDF ----
        # Schema:
        #   target_discharge(TIME, LAT, LON)             -- lead-independent
        #   <source>_discharge(TIME, LEAD, LAT, LON)     -- one entry per (date, lead)
        # No dedupe across leads. Sampler-padded duplicates (same source, same
        # date, same lead) just overwrite the same cell with the same value.
        ds_dates = self.test_dataloader.dataset.dates
        H_full, W_full = self.lat.shape[0], self.lon.shape[0]

        if daily_gathered:
            # Build the union of (date, lead) across all sources.
            all_idx_set = set()
            all_lead_set = set()
            for s, (idx_all, lead_all, _) in daily_gathered.items():
                all_idx_set.update(idx_all.tolist())
                if s != "target":
                    all_lead_set.update(lead_all.tolist())
            all_idx_np = np.array(sorted(all_idx_set), dtype=np.int64)
            all_leads = np.array(sorted(all_lead_set), dtype=np.int64)
            T = len(all_idx_np); L = len(all_leads)

            data_vars = {}
            for s, (idx_all, lead_all, arr_all) in daily_gathered.items():
                if s == "target":
                    # Dedupe per valid date (target is lead-independent).
                    order = np.argsort(idx_all, kind="stable")
                    idx_s = idx_all[order]; arr_s = arr_all[order]
                    keep = np.concatenate(([True], idx_s[1:] != idx_s[:-1]))
                    idx_s = idx_s[keep]; arr_s = arr_s[keep]
                    full = np.full((T, H_full, W_full), np.nan, dtype=np.float32)
                    pos = np.searchsorted(all_idx_np, idx_s)
                    full[pos] = arr_s
                    data_vars[f"{s}_discharge"] = (("TIME", "LAT", "LON"), full)
                else:
                    full = np.full((T, L, H_full, W_full), np.nan, dtype=np.float32)
                    t_pos = np.searchsorted(all_idx_np, idx_all)
                    l_pos = np.searchsorted(all_leads, lead_all)
                    full[t_pos, l_pos] = arr_all
                    data_vars[f"{s}_discharge"] = (("TIME", "LEAD", "LAT", "LON"), full)
            dates_out = ds_dates[all_idx_np]
            ds_daily = xr.Dataset(
                data_vars=data_vars,
                coords={"TIME": dates_out, "LEAD": all_leads,
                        "LAT": self.lat, "LON": self.lon},
            )
            if daily_output_path is None:
                daily_output_path = os.path.join(
                    self.config.get("outdir", "."), "daily_discharge.nc"
                )
            os.makedirs(os.path.dirname(daily_output_path) or ".", exist_ok=True)
            encoding = {
                v: {"zlib": True, "complevel": 4, "_FillValue": np.float32(np.nan)}
                for v in ds_daily.data_vars
            }
            ds_daily.to_netcdf(daily_output_path, encoding=encoding)
            print(f"saved per-day discharge to {daily_output_path}  "
                  f"(T={T} days, L={L} leads={all_leads.tolist()}, "
                  f"sources={list(daily_gathered.keys())})")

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
                    if not has_data[s][j]:
                        continue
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
    parser.add_argument("--steps", type=int, default=None,
                        help="Override the YAML's 'steps' (rollout depth) at inference time. "
                             "Lets a model trained with steps=1 be rolled out for any depth at "
                             "evaluation, producing predictions at leads 1..steps in "
                             "daily_discharge.nc. If omitted, the YAML's steps is used.")
    args = parser.parse_args()

    config = load_yaml_config(args.yaml_config)
    config = normalize_variable_config(config)
    config = validate_variable_config(config)
    if args.steps is not None:
        config["steps"] = args.steps
    infer = inference(config, args)
    if args.evaluate:
        infer.evaluate()
    elif args.predict_and_evaluate:
        infer.predict()
        infer.evaluate()
    else:
        infer.predict()
