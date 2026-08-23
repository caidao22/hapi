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
from dataloader import get_test_dataloader, build_bound_params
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
        # Inference is a single pass over the test range only, so read that
        # slice directly from inputdir via mmap rather than copying the full
        # multi-year archive (~170 GB) to scratch. allow_scratch_copy=False
        # selects the direct-slice branch even when mmapdir is set in the YAML.
        bundle = load_input_data(
            config, date_range=self.test_range, device=self.device,
            allow_scratch_copy=False,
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
        # Record the normalization actually in force. train.py prints this at
        # startup; without the same record on the inference side there is no
        # way to tell after the fact which stats a set of predictions used, so
        # a rewritten stats cache changes results with nothing in the log.
        # Physical-bound clip constants. Built before the table below so the
        # bounds can be a column in it. See dataloader.build_bound_params.
        self._bounds = build_bound_params(
            self.test_dataloader.dataset,
            self.num_prognostic,
            self.device,
            config["variables"],
        )
        _ds = self.test_dataloader.dataset
        print("======================================================================================")
        print("Variable             Center        Scale        Nonzeromins   Physical bounds")
        print("======================================================================================")
        for i, var in enumerate(config["in_variables"]):
            bnd = self._bounds.describe(i)
            print(
                "%-16.16s    %10.3e    %10.3e    %10.3e   %s"
                % (var, _ds.centers[i], _ds.scales[i], _ds.nonzeromins[i], bnd)
            )
        print("======================================================================================")
        print(f"stats source: {config['inputdir']}/normalization_stats.npz")
        self.criterion, self.loss_params = build_loss(config, self.device)
        # validation metric (weighted MSE) — prognostic variables only
        pw = config.get("prior_weights")
        self._val_weight = torch.tensor(pw, device=self.device) if pw else torch.ones(self.num_prognostic, device=self.device)
        # Optional precipitation-perturbation sensitivity study. Emulates imperfect
        # NWP forcing at leads >= 2 by perturbing the precipitation field injected at
        # each fed-back rollout step; the lead-1 forcing (already in the input window)
        # is left exact, matching the operational forecast-of-forecast setting.
        #
        # Following the hydrological-ensemble literature, the perturbation is
        # MULTIPLICATIVE in physical space and zero-preserving:
        #     p' = p * exp(eps),   eps ~ N(0, sigma^2)
        # so dry cells stay dry and the error scales with rainfall intensity. Because
        # precipitation is stored as log1p(p) with no subsequent standardization, this
        # is applied as x' = log1p(expm1(x) * exp(eps)).
        #
        # eps is correlated in space (Gaussian blur, forcing_noise_smooth grid cells)
        # and in time across rollout steps (AR(1) with forcing_noise_ar), since
        # forecast error accumulates coherently rather than as white noise.
        #
        # Configured here from the YAML; a sensitivity sweep can re-call
        # configure_forcing_noise() on this same object to change levels without
        # rebuilding the model or reloading data, so one entry point runs
        # identically under `python` (CPU / single GPU) and `torchrun`
        # (multi-GPU sharded eval) — the process group is created once here,
        # not once per level.
        self.configure_forcing_noise(
            std=config.get("forcing_noise_std", 0.0),
            smooth=config.get("forcing_noise_smooth", 0.0),
            ar=config.get("forcing_noise_ar", 0.8),
            variables=config.get("forcing_noise_variables", ["total_precipitation"]),
            seed=config.get("forcing_noise_seed", 0),
        )
        # Optional persistence forcing (discharge-only ablation): named forcing
        # channels are held at their last-observed value through the rollout
        # instead of injected from ground truth. Off by default.
        self.configure_persistence_forcing(config.get("persist_forcing_variables"))
        self.model = self.get_model()
        self.restore_checkpoint(
            load_best=True, filepath=self.config["outdir"], modelonly=True
        )
        print("finished loading checkpoint")
        self.model.eval()

    def configure_forcing_noise(self, std, smooth=0.0, ar=0.8,
                                variables=None, seed=0):
        """(Re)configure the precipitation-perturbation sensitivity study on an
        already-built inference object, without rebuilding the model or
        reloading data. Calling this once per level lets a sweep reuse a single
        process group, so the same entry point works under `python` (CPU or
        single GPU) and `torchrun` (multi-GPU sharded eval) with no per-level
        re-init. Safe to call repeatedly; ``std <= 0`` disables perturbation."""
        self.forcing_noise_std = float(std)
        self.forcing_noise_smooth = float(smooth)
        self.forcing_noise_ar = float(ar)
        self.forcing_noise_seed = int(seed)
        # Which forcing channels to perturb, as indices into the forcing block.
        # Default: precipitation only (dominant error source; Tang et al. 2023).
        self._perturb_names = variables or ["total_precipitation"]
        self._perturb_idx, self._perturb_norm = [], []
        self._eps_prev = None  # AR(1) state, reset per batch
        if self.forcing_noise_std <= 0:
            return
        forcing_vars = self.config["in_variables"][
            self.num_prognostic:self.num_prognostic + self.num_forcing]
        cnorm = self.config.get("custom_norm") or []
        for j, name in enumerate(forcing_vars):
            if name in self._perturb_names:
                self._perturb_idx.append(j)
                self._perturb_norm.append(
                    cnorm[self.num_prognostic + j] if cnorm else "std")
        if not self._perturb_idx:
            raise ValueError(
                f"forcing_noise_variables={self._perturb_names} matched no "
                f"forcing variable; available: {forcing_vars}")
        self._forcing_noise_gen = torch.Generator(device=self.device)
        self._forcing_noise_gen.manual_seed(self.forcing_noise_seed)
        self._forcing_noise_kernel = (
            self._build_gaussian_kernel(self.forcing_noise_smooth)
            if self.forcing_noise_smooth > 0 else None)
        if ismain():
            print(f"Precip perturbation enabled: sigma={self.forcing_noise_std} "
                  f"(multiplicative, log-space), vars="
                  f"{[forcing_vars[j] for j in self._perturb_idx]} "
                  f"norm={self._perturb_norm}, smooth={self.forcing_noise_smooth} px, "
                  f"AR(1)={self.forcing_noise_ar}, seed={self.forcing_noise_seed}")

    def configure_persistence_forcing(self, variables=None):
        """Hold the named forcing channels at their last-observed (analysis-time)
        value through the whole rollout instead of injecting ground truth.

        Used for the fair discharge-only ablation: the land-surface variables the
        discharge-only model does not predict (runoff_water_equivalent,
        snow_depth_water_equivalent, soil_wetness_index) are assumed to persist
        rather than being handed their true future state, which the 4-variable
        model must instead predict autoregressively. Atmospheric forcings still
        get ground truth. Empty/None disables it (default; nothing changes).

        Populates ``self._persist_ch``: channel indices (in the full variable
        stack) whose analysis-time value is snapshotted at each batch start and
        written back over the ground-truth forcing at every rollout step.
        """
        names = list(variables or [])
        self._persist_ch = []
        if not names:
            return
        forcing_vars = self.config["in_variables"][
            self.num_prognostic : self.num_prognostic + self.num_forcing]
        for j, name in enumerate(forcing_vars):
            if name in names:
                self._persist_ch.append(self.num_prognostic + j)
        if not self._persist_ch:
            raise ValueError(
                f"persist_forcing_variables={names} matched no forcing "
                f"variable; available: {forcing_vars}")
        if ismain():
            persisted = [self.config["in_variables"][c] for c in self._persist_ch]
            print(f"Persistence forcing enabled for: {persisted} "
                  f"(held at last-observed value through rollout)")

    def _build_gaussian_kernel(self, sigma):
        """1D separable Gaussian kernel (as a (1,1,k) tensor) for spatial blur."""
        radius = max(1, int(round(3 * sigma)))
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=self.device)
        k = torch.exp(-0.5 * (x / sigma) ** 2)
        k = k / k.sum()
        return k.view(1, 1, -1)

    def _spatial_field(self, shape, dtype):
        """Unit-variance Gaussian field of ``shape`` (B, n, H, W), spatially
        correlated when a smoothing kernel is configured."""
        z = torch.randn(shape, generator=self._forcing_noise_gen,
                        device=self.device, dtype=dtype)
        if self._forcing_noise_kernel is None:
            return z
        import torch.nn.functional as F
        k = self._forcing_noise_kernel.to(dtype)
        r = k.shape[-1] // 2
        B, C, H, W = z.shape
        x = z.reshape(B * C, 1, H, W)
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
        x = x.reshape(B, C, H, W)
        # blurring shrinks variance; renormalize to unit marginal std
        return x / x.std().clamp_min(1e-6)

    def reset_forcing_noise(self):
        """Clear the AR(1) state so each batch starts a fresh error trajectory."""
        self._eps_prev = None

    def _apply_precip_perturbation(self, forcing):
        """Multiplicative, zero-preserving perturbation of selected forcing
        channels. ``forcing`` is (B, C_forcing, H, W) in normalized space and is
        returned perturbed (not modified in place).

        For log1p channels the physical field is p = expm1(x), so
            p' = p * exp(eps)  =>  x' = log1p(expm1(x) * exp(eps)),
        which leaves p = 0 cells untouched. For std-normalized channels the same
        multiplicative factor is applied in physical space via denormalize /
        renormalize. eps is AR(1) in rollout step and correlated in space.
        """
        B, _, H, W = forcing.shape
        n = len(self._perturb_idx)
        innov = self._spatial_field((B, n, H, W), forcing.dtype)
        a = self.forcing_noise_ar
        if self._eps_prev is None or self._eps_prev.shape != innov.shape:
            eps = innov                      # stationary start
        else:
            eps = a * self._eps_prev + (1.0 - a ** 2) ** 0.5 * innov
        self._eps_prev = eps
        factor = torch.exp(self.forcing_noise_std * eps)

        out = forcing.clone()
        for i, (j, norm) in enumerate(zip(self._perturb_idx, self._perturb_norm)):
            if norm == "log1p":
                p = torch.expm1(out[:, j]).clamp_min(0.0)
                out[:, j] = torch.log1p(p * factor[:, i])
            elif norm == "std":
                c = self._forcing_center(j).to(out.device)
                s = self._forcing_scale(j).to(out.device)
                p = out[:, j] * s + c
                out[:, j] = (p * factor[:, i] - c) / s
            else:
                # minmax / na: multiplicative scaling is not meaningful; skip
                continue
        return out

    def _forcing_center(self, j):
        return self.test_dataloader.dataset.centers[self.num_prognostic + j]

    def _forcing_scale(self, j):
        return self.test_dataloader.dataset.scales[self.num_prognostic + j]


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
        to ``daily_prognostics.nc`` next to the metrics CSV. Per-day arrays
        are always written.

        Every prognostic channel is scored, not just discharge. Each is one
        more entry in ``sources`` (see ``src_spec``), so they share the same
        accumulators, gather, and output files:

        * ``evaluation_metrics.csv``: rows with ``source = hapi/<variable>``
        * ``daily_prognostics.nc``: ``<variable>_pred`` / ``<variable>_target``

        The set is ``out_variables[:num_prognostic]``, so it is
        config-dependent (4 for role-aware, 1 for discharge-only) -- never
        hard-code it; the run prints the list. Discharge is re-registered as
        ``hapi/<discharge>``: a self-check whose continuous rows must match
        the plain ``hapi`` ones.
        """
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

        # Flood-detection metrics need the GloFAS return-level files (ECMWF's
        # Gumbel/L-moments fits to the v4 reanalysis, not fitted here). Those do not
        # exist for a grid or region whose thresholds have not been fitted, and
        # that must not stop an inference run -- this is the only path that
        # writes prediction fields, so a missing threshold set degrades to
        # continuous metrics rather than failing. Partial coverage is still an
        # error: scoring a silent subset of return periods is worse than
        # stopping, so _load_flood_thresholds keeps raising in that case.
        have = [rp for rp in return_periods if os.path.isfile(os.path.join(
            threshold_dir, f"flood_threshold_glofas_v4_rl_{rp}.nc"))]
        if have:
            thresholds = self._load_flood_thresholds(return_periods, threshold_dir)  # (n_rp, H, W)
        else:
            thresholds = None
            if ismain():
                print(f"WARNING: no flood_threshold_glofas_v4_rl_*.nc under "
                      f"{threshold_dir} -- skipping flood-detection metrics; "
                      f"writing continuous metrics and prediction fields only.",
                      flush=True)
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

        # One entry per scored series, baselines and prognostics alike, so all
        # share one accumulator, gather, and writer. `thresholds=None` means
        # continuous-only: the return levels are discharge-specific.
        src_spec = {s: {"mask": valid_mask, "nvalid": n_valid_per_sample,
                        "thresholds": thresholds, "field": "discharge"}
                    for s in sources}
        extra = []
        for k in range(self.num_prognostic):
            mk = self.masks[k].bool()
            nvk = int(mk.sum().item())
            name = self.out_variables[k]
            if nvk == 0:      # all-zero channel: NSE/KGE would be 0/0
                if ismain():
                    print(f"  skipping prognostic '{name}': mask is empty",
                          flush=True)
                continue
            key = f"hapi/{name}"
            src_spec[key] = {"mask": mk, "nvalid": nvk, "thresholds": None,
                             "field": name, "channel": k}
            extra.append(key)
        prog_sources = tuple(extra)
        sources = sources + prog_sources
        if ismain():
            # The list, not just a count -- the set is config-dependent, so
            # this is the record of what these outputs cover.
            print(f"  prognostics scored ({len(extra)}): "
                  f"{[src_spec[s]['field'] for s in extra]}", flush=True)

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
        for _sp in src_spec.values():
            _sp["m2"] = _sp["mask"]                            # (H, W)
            _sp["m4"] = _sp["mask"].unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        def _accumulate(a, j, pred_phys, tgt_phys, spec):
            m2, m4 = spec["m2"], spec["m4"]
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
            a["n_cells"][j] += pred_phys.shape[0] * spec["nvalid"]

            thr = spec["thresholds"]
            if thr is None:      # continuous-only series (non-discharge)
                return
            pred_ev = pred_phys.unsqueeze(1) >= thr.unsqueeze(0)  # (B, n_rp, H, W)
            tgt_ev = tgt_phys.unsqueeze(1) >= thr.unsqueeze(0)
            a["tp"][j] += (pred_ev & tgt_ev & m4).sum(dim=(0, 2, 3))
            a["fp"][j] += (pred_ev & ~tgt_ev & m4).sum(dim=(0, 2, 3))
            a["fn"][j] += (~pred_ev & tgt_ev & m4).sum(dim=(0, 2, 3))
            a["tn"][j] += (~pred_ev & ~tgt_ev & m4).sum(dim=(0, 2, 3))

        # Per-day arrays (rank-local, moved to CPU per batch to bound GPU mem).
        # daily[s]["idx"]  : list of (n_local,) int64 dataset indices (valid date)
        # daily[s]["lead"] : list of (n_local,) int64 rollout lead (1..steps)
        # daily[s]["arr"]  : list of (n_local, H, W) float32 prediction arrays
        # GloFAS only emits rows for the leads it covers. Prognostic targets
        # get keys so they ride the same gather; discharge is excluded because
        # "hapi"/"target" already carry it.
        daily_keys = sources + ("target",) + tuple(
            f"target/{src_spec[s]['field']}" for s in prog_sources
            if src_spec[s]["channel"] != d_idx)
        daily = {s: {"idx": [], "lead": [], "arr": []} for s in daily_keys}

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
                if self.forcing_noise_std > 0:
                    self.reset_forcing_noise()
                # Snapshot analysis-time value of any persistence-forced channels
                persist_vals = (input[:, -1, self._persist_ch].clone()
                                if self._persist_ch else None)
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
                    # One `output` serves both the saved fields and the rollout
                    # feedback, so the two agree. Re-mask after: clipping runs
                    # over the whole grid, and a nonzero lo_fill (any
                    # `std`-normed prognostic) would overwrite the out-of-domain
                    # padding. Every prognostic today maps 0 -> 0, so this is
                    # insurance, not a fix.
                    output = self._bounds.apply(output)
                    if self.masks is not None:
                        output = output * self.masks[: self.num_prognostic]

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

                    _accumulate(acc["hapi"], j, pred_phys, tgt_phys,
                                src_spec["hapi"])
                    _accumulate(acc["persistence"], j, pers_phys, tgt_phys,
                                src_spec["persistence"])
                    valid_idx_j = target_idx[:, j].cpu().numpy().astype(np.int64)
                    lead_j = np.full(len(valid_idx_j), j + 1, dtype=np.int64)

                    # Other channels of the same `output` / `target[:, j]`.
                    for s in prog_sources:
                        spec = src_spec[s]
                        ks = slice(spec["channel"], spec["channel"] + 1)
                        p_phys = ds_dataset._custom_denormalize(
                            output[:, 0, ks], ks)[:, 0]
                        t_phys = ds_dataset._custom_denormalize(
                            target[:, j, ks], ks)[:, 0]
                        _accumulate(acc[s], j, p_phys, t_phys, spec)
                        if spec["channel"] == d_idx:
                            continue   # discharge fields already stored below
                        for key, arr in ((s, p_phys), (f"target/{spec['field']}",
                                                       t_phys)):
                            daily[key]["idx"].append(valid_idx_j)
                            daily[key]["lead"].append(lead_j)
                            daily[key]["arr"].append(
                                arr.detach().cpu().numpy().astype(np.float32))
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
                        if bi == 0 and ismain() and thresholds is not None:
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
                        _accumulate(acc["glofas"], j, gph, tgt_phys,
                                    src_spec["glofas"])
                        daily["glofas"]["idx"].append(valid_idx_j)
                        daily["glofas"]["lead"].append(lead_j)
                        daily["glofas"]["arr"].append(gph.detach().cpu().numpy().astype(np.float32))

                    # advance rollout
                    input = torch.cat((input[:, 1:], input[:, 0:1]), dim=1)
                    input[:, -1, : self.num_prognostic] = output[:, 0]
                    if self.num_forcing > 0:
                        forcing = target[:, j, self.num_prognostic :]
                        if getattr(self, "forcing_noise_std", 0.0) > 0:
                            forcing = self._apply_precip_perturbation(forcing)
                        input[:, -1, self.num_prognostic : self.num_prognostic + self.num_forcing] = forcing
                        if self._persist_ch:  # override with held analysis-time value
                            input[:, -1, self._persist_ch] = persist_vals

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
        # Wide `source` column: `hapi/<variable>` names run to ~32 chars.
        print(f"{'source':>40} {'lead':>5} {'RMSE':>12} {'MAE':>12} {'NSE':>10} {'KGE':>10}")
        # `acc[s]["n_cells"][j] == 0` means source s has no data at lead j+1
        # (e.g., GloFAS has only 24/48/72h leads). Skip those rows everywhere.
        has_data = {s: [int(acc[s]["n_cells"][j].item()) > 0 for j in range(steps)] for s in sources}
        for s in sources:
            m = metrics[s]
            for j in range(steps):
                if not has_data[s][j]:
                    continue
                print(f"{s:>40} {j+1:>5} {m['rmse'][j].item():>12.4f} {m['mae'][j].item():>12.4f} "
                      f"{m['nse'][j].item():>10.4f} {m['kge'][j].item():>10.4f}")

        print("\nCategorical metrics by return period (pooled over CONUS pixels):")
        for j in range(steps):
            print(f"\n  lead_time = {j+1} day(s)")
            print(f"  {'source':>12} {'RP(yr)':>8} {'F1':>8} {'POD':>8} {'FAR':>8} {'CSI':>8} {'TP':>10} {'FP':>10} {'FN':>10}")
            for s in sources:
                if not has_data[s][j] or src_spec[s]["thresholds"] is None:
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
                if not (s == "target" or s.startswith("target/")):
                    all_lead_set.update(lead_all.tolist())
            all_idx_np = np.array(sorted(all_idx_set), dtype=np.int64)
            all_leads = np.array(sorted(all_lead_set), dtype=np.int64)
            T = len(all_idx_np); L = len(all_leads)

            data_vars = {}
            def _var_name(s):
                """Baselines keep the legacy `<source>_discharge` names; the
                extra prognostics become `<variable>_pred` / `_target`."""
                if s.startswith("hapi/"):
                    return f"{s.split('/', 1)[1]}_pred"
                if s.startswith("target/"):
                    return f"{s.split('/', 1)[1]}_target"
                return f"{s}_discharge"

            for s, (idx_all, lead_all, arr_all) in daily_gathered.items():
                # Targets are lead-independent: the truth at a valid date is
                # the same whichever rollout step produced it.
                if s == "target" or s.startswith("target/"):
                    # Dedupe per valid date (target is lead-independent).
                    order = np.argsort(idx_all, kind="stable")
                    idx_s = idx_all[order]; arr_s = arr_all[order]
                    keep = np.concatenate(([True], idx_s[1:] != idx_s[:-1]))
                    idx_s = idx_s[keep]; arr_s = arr_s[keep]
                    full = np.full((T, H_full, W_full), np.nan, dtype=np.float32)
                    pos = np.searchsorted(all_idx_np, idx_s)
                    full[pos] = arr_s
                    data_vars[_var_name(s)] = (("TIME", "LAT", "LON"), full)
                else:
                    full = np.full((T, L, H_full, W_full), np.nan, dtype=np.float32)
                    t_pos = np.searchsorted(all_idx_np, idx_all)
                    l_pos = np.searchsorted(all_leads, lead_all)
                    full[t_pos, l_pos] = arr_all
                    data_vars[_var_name(s)] = (("TIME", "LEAD", "LAT", "LON"), full)
            dates_out = ds_dates[all_idx_np]
            ds_daily = xr.Dataset(
                data_vars=data_vars,
                coords={"TIME": dates_out, "LEAD": all_leads,
                        "LAT": self.lat, "LON": self.lon},
            )
            if daily_output_path is None:
                daily_output_path = os.path.join(
                    self.config.get("outdir", "."), "daily_prognostics.nc"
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
                    if src_spec[s]["thresholds"] is None:
                        # No return levels -> contingency counters are all
                        # zero; emitting F1/POD would report 0.0 as a value.
                        continue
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
                        help="Accepted for backward compatibility; evaluation is now the only "
                             "and default behaviour. Scores every prognostic variable, not just "
                             "discharge: the extra ones appear as source='hapi/<variable>' in "
                             "evaluation_metrics.csv and as {var}_pred/{var}_target in "
                             "daily_prognostics.nc. Where the GloFAS return-level files are absent, "
                             "flood-detection metrics are skipped and continuous metrics and "
                             "prediction fields are still written.")
    parser.add_argument("--steps", type=int, default=None,
                        help="Override the YAML's 'steps' (rollout depth) at inference time. "
                             "Lets a model trained with steps=1 be rolled out for any depth at "
                             "evaluation, producing predictions at leads 1..steps in "
                             "daily_prognostics.nc. If omitted, the YAML's steps is used.")
    args = parser.parse_args()

    config = load_yaml_config(args.yaml_config)
    config = normalize_variable_config(config)
    config = validate_variable_config(config)
    if args.steps is not None:
        config["steps"] = args.steps
    infer = inference(config, args)
    # evaluate() is the only writer now. It supersedes the former predict():
    # same prediction fields, plus every rollout lead, plus the persistence and
    # GloFAS baselines, in physical units. predict() wrote normalized values,
    # which made any metric derived from its NetCDF silently incomparable.
    infer.evaluate()
