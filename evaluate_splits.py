"""Post-hoc per-subset evaluation.

Reads per-day discharge NetCDFs (one ground-truth NC + one per model) and writes:

  --csv PATH                aggregated (source, subset, RP, metric) numbers
                            for the appendix tables (Tab. splits_f1 / splits_cont).
                            Single combined CSV, sources interleaved.

  --out_dir DIR             one output NetCDF per source, written as
                            DIR/<source_name>_subset_metrics.nc. Each NC holds
                            per-cell NSE arrays (one per subset) + bootstrap-day
                            F1 arrays (B per subset) used by the violin figure
                            in paper/plot_subset_violins.py.

Both outputs share the same NetCDF read + subset masks + thresholds so the
violin medians line up with the table means.

Sources can be supplied two ways:

  1. ``--run_dir DIR`` (back-compat): infers
       --target DIR/daily_prognostics.nc:target_discharge
       --source hapi=DIR/daily_prognostics.nc:model_discharge
       --source persistence=DIR/daily_prognostics.nc:persistence_discharge
       --source glofas=DIR/daily_prognostics.nc:glofas_discharge

  2. Explicit ``--target PATH:VAR`` plus one or more
     ``--source NAME=PATH:VAR``. Add a new model later by rerunning the script
     with just that model's --source and --out_dir; the existing per-source
     NetCDFs aren't touched, the plot script picks the new one up by --input.

Subsets:

  conus          all 414,795 valid CONUS cells     (CSV only)
  aifas          AIFAS diagnostic river points
  flood          cells exceeding the 2-yr threshold during the test window
                 (paper display name: 'flood-active')
  uparea_small   upstream drainage area < 500 km^2 (headwaters)
  uparea_medium  500-5000 km^2
  uparea_large   > 5000 km^2 (major rivers)

Mask scattering matches the existing CSV consumers; for the per-source NC
output the violin-friendly display names ('flood-active', 'uparea-small', ...)
are used as the dimension suffixes.

Notes:
- daily_prognostics.nc carries one prediction per (source, valid_date); the
  dedupe in inference.evaluate() keeps the first contribution at each valid
  date, mixing rollout leads across dates. Treat the resulting metrics as a
  single mixed-lead snapshot; lead-stratified numbers stay in
  evaluation_metrics.csv from the in-loop accumulators.
- Subset masks come from cached_masks/. The 414,795-flat boolean arrays are
  scattered onto the (512, 1152) daily grid via the GloFAS global valid mask.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
import xarray as xr


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
CACHED_MASKS_DIR = os.path.join(REPO_ROOT, "cached_masks")
GLOBAL_MASK_NC = os.path.join(REPO_ROOT, "data/mask_valid.nc")
THRESHOLD_DIR = os.path.join(REPO_ROOT, "data")

RETURN_PERIODS = [1.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
DEFAULT_SOURCES = ("hapi", "persistence", "glofas")  # for --run_dir back-compat

# CSV-side keys -> violin/NC-side display keys (paper-matching).
# CSV keeps the legacy underscored keys to preserve existing table consumers;
# the per-source NC uses display keys as dim suffixes.
SUBSET_DISPLAY = {
    "aifas": "aifas",
    "flood": "flood-active",
    "uparea_small": "uparea-small",
    "uparea_medium": "uparea-medium",
    "uparea_large": "uparea-large",
}


def parse_source_spec(spec):
    """Parse ``name=path:varname`` into (name, path, varname)."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"--source must look like 'name=path:varname', got {spec!r}"
        )
    name, rest = spec.split("=", 1)
    if ":" not in rest:
        raise argparse.ArgumentTypeError(
            f"--source path must include ':varname', got {spec!r}"
        )
    path, var = rest.rsplit(":", 1)
    return name.strip(), path.strip(), var.strip()


def load_target(spec):
    """Open the target NetCDF and return (data, lat, lon, time)."""
    if ":" not in spec:
        raise SystemExit("--target must be path:varname")
    path, var = spec.rsplit(":", 1)
    if not os.path.exists(path):
        raise SystemExit(f"target NetCDF not found: {path}")
    ds = xr.open_dataset(path)
    if var not in ds.data_vars:
        raise SystemExit(f"variable {var!r} not in {path}; available: {list(ds.data_vars)}")
    lat = ds.LAT.values; lon = ds.LON.values; time = ds.TIME.values
    target = ds[var].values.astype(np.float32)
    ds.close()
    return target, lat, lon, time, path, var


MIXED_LEAD_SENTINEL = -1  # used when a source NC is 3-D (no LEAD dim)


def load_source(name, path, var, ref_lat, ref_lon, ref_time):
    """Load a (T, L, H, W) prediction array + lead coords.

    Accepts source NCs with dims (TIME, LAT, LON) [single-lead, encoded as
    lead = MIXED_LEAD_SENTINEL = -1] or (TIME, LEAD, LAT, LON) [multi-lead].
    Returns (values_4d, lead_coords) where values_4d is float32 shape (T, L, H, W)
    and lead_coords is an int64 array of length L.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"source {name!r}: {path} does not exist")
    ds = xr.open_dataset(path)
    if var not in ds.data_vars:
        raise KeyError(
            f"source {name!r}: variable {var!r} not in {path}. "
            f"Available: {list(ds.data_vars)}"
        )
    arr = ds[var]
    if arr.ndim not in (3, 4):
        raise ValueError(
            f"source {name!r}: {var!r} must be 3-D (TIME, LAT, LON) or "
            f"4-D (TIME, LEAD, LAT, LON), got shape {arr.shape}"
        )
    # Rename dims to canonical names
    if arr.ndim == 3:
        time_name, lat_name, lon_name = arr.dims
        rename_map = {time_name: "TIME", lat_name: "LAT", lon_name: "LON"}
    else:
        time_name, lead_name, lat_name, lon_name = arr.dims
        rename_map = {time_name: "TIME", lead_name: "LEAD",
                      lat_name: "LAT", lon_name: "LON"}
    try:
        arr = arr.rename(rename_map)
    except Exception:
        pass
    if not np.array_equal(arr.LAT.values, ref_lat):
        raise ValueError(
            f"source {name!r}: LAT does not match reference grid "
            f"(source LAT[0:3]={arr.LAT.values[:3]}, ref LAT[0:3]={ref_lat[:3]})"
        )
    if not np.array_equal(arr.LON.values, ref_lon):
        raise ValueError(f"source {name!r}: LON does not match reference grid")
    src_time = np.array([str(t)[:10] for t in arr.TIME.values])
    ref_time_str = np.array([str(t)[:10] for t in ref_time])
    if not np.array_equal(src_time, ref_time_str):
        try:
            arr = arr.sel(TIME=ref_time)
        except Exception:
            raise ValueError(
                f"source {name!r}: TIME does not match target. "
                f"source[0]={src_time[0]} source[-1]={src_time[-1]}, "
                f"ref[0]={ref_time_str[0]} ref[-1]={ref_time_str[-1]}"
            )
    if arr.ndim == 3:
        values_4d = arr.values.astype(np.float32)[:, None, :, :]
        lead_coords = np.array([MIXED_LEAD_SENTINEL], dtype=np.int64)
    else:
        # Move LEAD to axis 1 if not already
        arr = arr.transpose("TIME", "LEAD", "LAT", "LON")
        values_4d = arr.values.astype(np.float32)
        lead_coords = np.asarray(arr.LEAD.values, dtype=np.int64)
    ds.close()
    return values_4d, lead_coords


def build_subset_masks_on_grid(lat, lon):
    """Map cached_masks/*.npz onto the (LAT, LON) daily grid."""
    g = xr.open_dataset(GLOBAL_MASK_NC)
    g_mv = g.mask_valid.values > 0  # (3000, 7200)
    H_g, W_g = g_mv.shape

    g_valid_flat_idx = np.flatnonzero(g_mv.flatten())  # (6,221,926,)
    conus = np.load(os.path.join(CACHED_MASKS_DIR, "conus.npz"))["conus_mask"]
    if conus.size != g_valid_flat_idx.size:
        raise RuntimeError(
            f"conus.npz size {conus.size} != global valid count {g_valid_flat_idx.size}"
        )

    conus_flat_idx_g = g_valid_flat_idx[conus]
    conus_i_g = conus_flat_idx_g // W_g
    conus_j_g = conus_flat_idx_g % W_g

    H_c, W_c = lat.size, lon.size
    lat_offset_g = int(round((89.975 - float(lat[0])) / 0.05))
    lon_offset_g = int(round((float(lon[0]) - (-179.975)) / 0.05))
    conus_i_c = conus_i_g - lat_offset_g
    conus_j_c = conus_j_g - lon_offset_g

    in_bounds = (
        (conus_i_c >= 0) & (conus_i_c < H_c) & (conus_j_c >= 0) & (conus_j_c < W_c)
    )
    if not in_bounds.all():
        raise RuntimeError(
            f"{(~in_bounds).sum()} CONUS cells fall outside the daily grid "
            f"(LAT[0]={float(lat[0]):.4f}, LON[0]={float(lon[0]):.4f}, "
            f"H={H_c}, W={W_c}); check grid alignment."
        )

    def scatter(values_414k):
        m = np.zeros((H_c, W_c), dtype=bool)
        m[conus_i_c[values_414k], conus_j_c[values_414k]] = True
        return m

    aifas = np.load(os.path.join(CACHED_MASKS_DIR, "aifas.npz"))["aifas"]
    flood = np.load(os.path.join(CACHED_MASKS_DIR, "flood.npz"))["ever_flooded"]
    uparea = np.load(os.path.join(CACHED_MASKS_DIR, "uparea.npz"))
    g.close()
    return {
        "conus":         scatter(np.ones_like(aifas, dtype=bool)),
        "aifas":         scatter(aifas),
        "flood":         scatter(flood),
        "uparea_small":  scatter(uparea["small"]),
        "uparea_medium": scatter(uparea["medium"]),
        "uparea_large":  scatter(uparea["large"]),
    }


def load_thresholds_on_grid(lat, lon, rps=RETURN_PERIODS):
    """Per-cell GloFAS return-level thresholds aligned to the daily grid.

    NaN cells are mapped to +inf so they never trigger a positive detection.
    """
    out = {}
    for rp in rps:
        path = os.path.join(THRESHOLD_DIR, f"flood_threshold_glofas_v4_rl_{rp}.nc")
        ds = xr.open_dataset(path)
        var = f"rl_{rp}"
        if var not in ds.data_vars:
            var = list(ds.data_vars)[0]
        sub = ds[var].sel(
            lat=lat.values, lon=lon.values, method="nearest", tolerance=0.01
        )
        arr = sub.values.astype(np.float32)
        out[rp] = np.where(np.isfinite(arr), arr, np.inf)
        ds.close()
    return out


def compute_metrics(pred, tgt, mask, thresholds):
    """Aggregated continuous + categorical metrics on (mask, time) pairs.

    Stream over time to keep memory bounded; accumulators are float64 sums.
    NaN in pred or tgt drops that (cell, t) pair from contributions.
    """
    T = pred.shape[0]
    rps = list(thresholds.keys())
    n_rp = len(rps)
    thr_stack = np.stack([thresholds[rp] for rp in rps], axis=0)

    sum_p = sum_t = sum_pp = sum_tt = sum_pt = 0.0
    sum_abs = sum_sq = 0.0
    n_cells = 0
    tp = np.zeros(n_rp, dtype=np.int64)
    fp = np.zeros(n_rp, dtype=np.int64)
    fn = np.zeros(n_rp, dtype=np.int64)
    tn = np.zeros(n_rp, dtype=np.int64)

    m2 = mask
    for t in range(T):
        p_t = pred[t]; g_t = tgt[t]
        valid = m2 & np.isfinite(p_t) & np.isfinite(g_t)
        if not valid.any():
            continue
        p = p_t[valid].astype(np.float64)
        g = g_t[valid].astype(np.float64)
        d = p - g
        n_cells += p.size
        sum_p += p.sum(); sum_t += g.sum()
        sum_pp += (p * p).sum(); sum_tt += (g * g).sum(); sum_pt += (p * g).sum()
        sum_abs += np.abs(d).sum(); sum_sq += (d * d).sum()
        for k, rp in enumerate(rps):
            thr_k = thr_stack[k]
            pe = (p_t >= thr_k) & valid
            te = (g_t >= thr_k) & valid
            tp[k] += int((pe & te).sum())
            fp[k] += int((pe & ~te).sum())
            fn[k] += int((~pe & te).sum())
            tn[k] += int((~pe & ~te & valid).sum())

    if n_cells == 0:
        return None
    n = float(n_cells)
    mae = sum_abs / n
    rmse = float(np.sqrt(sum_sq / n))
    var_t = sum_tt - sum_t * sum_t / n
    nse = 1.0 - sum_sq / max(var_t, 1e-12)
    std_p = float(np.sqrt(max((sum_pp - sum_p * sum_p / n) / n, 0)))
    std_t = float(np.sqrt(max((sum_tt - sum_t * sum_t / n) / n, 0)))
    cov = (sum_pt - sum_p * sum_t / n) / n
    r = cov / max(std_p * std_t, 1e-12)
    mean_p = sum_p / n; mean_t = sum_t / n
    alpha = std_p / max(std_t, 1e-12)
    beta = mean_p / max(mean_t, 1e-12)
    kge = 1.0 - float(np.sqrt(max((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2, 0)))

    continuous = {"MAE": float(mae), "RMSE": rmse, "NSE": float(nse), "KGE": kge}
    categorical = {}
    for k, rp in enumerate(rps):
        tp_k, fp_k, fn_k, tn_k = int(tp[k]), int(fp[k]), int(fn[k]), int(tn[k])
        precision = tp_k / max(tp_k + fp_k, 1)
        recall = tp_k / max(tp_k + fn_k, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        far = fp_k / max(tp_k + fp_k, 1)
        csi = tp_k / max(tp_k + fp_k + fn_k, 1)
        categorical[rp] = {
            "F1": f1, "POD": recall, "FAR": far, "CSI": csi,
            "TP": tp_k, "FP": fp_k, "FN": fn_k, "TN": tn_k,
        }
    return {"continuous": continuous, "categorical": categorical}


def per_cell_nse(pred, tgt, mask, chunk=32):
    """Per-cell NSE over the time axis (one NSE per masked cell).

    Cells with <30 valid days or near-zero target variance get NaN.
    """
    T, H, W = pred.shape
    idx = np.flatnonzero(mask.ravel())
    out = np.full(idx.size, np.nan, dtype=np.float64)
    sum_g = np.zeros(idx.size, dtype=np.float64)
    sum_gg = np.zeros(idx.size, dtype=np.float64)
    sum_d2 = np.zeros(idx.size, dtype=np.float64)
    n_valid = np.zeros(idx.size, dtype=np.int64)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        p = pred[t0:t1].reshape(t1 - t0, H * W)[:, idx].astype(np.float64)
        g = tgt[t0:t1].reshape(t1 - t0, H * W)[:, idx].astype(np.float64)
        valid = np.isfinite(p) & np.isfinite(g)
        p = np.where(valid, p, 0.0)
        g = np.where(valid, g, 0.0)
        n_valid += valid.sum(axis=0)
        sum_g += g.sum(axis=0)
        sum_gg += (g * g).sum(axis=0)
        sum_d2 += ((p - g) ** 2 * valid).sum(axis=0)
    mean_g = np.divide(sum_g, n_valid, out=np.zeros_like(sum_g), where=n_valid > 0)
    var_g = sum_gg - n_valid * mean_g * mean_g
    ok = (n_valid >= 30) & (var_g > 1e-9)
    out[ok] = 1.0 - sum_d2[ok] / var_g[ok]
    return out


def per_cell_f1(pred, tgt, mask, threshold, chunk=32):
    """Per-cell F1 over the time axis (one F1 per masked cell).

    F1_c = 2*TP_c / (2*TP_c + FP_c + FN_c). Cells with no positive events
    (TP+FP+FN = 0, i.e., neither model nor target ever crosses the threshold)
    get NaN. NaN-valued cells in pred or tgt at a given timestep are dropped
    from that timestep's contribution to that cell.
    """
    T, H, W = pred.shape
    idx = np.flatnonzero(mask.ravel())
    thr = threshold.ravel()[idx]
    tp = np.zeros(idx.size, dtype=np.int64)
    fp = np.zeros(idx.size, dtype=np.int64)
    fn = np.zeros(idx.size, dtype=np.int64)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        p = pred[t0:t1].reshape(t1 - t0, H * W)[:, idx]
        g = tgt[t0:t1].reshape(t1 - t0, H * W)[:, idx]
        valid = np.isfinite(p) & np.isfinite(g)
        pe = (p >= thr[None, :]) & valid
        ge = (g >= thr[None, :]) & valid
        tp += (pe & ge).sum(axis=0)
        fp += (pe & ~ge).sum(axis=0)
        fn += (~pe & ge).sum(axis=0)
    out = np.full(idx.size, np.nan, dtype=np.float64)
    denom = 2 * tp + fp + fn
    ok = denom > 0
    out[ok] = (2.0 * tp[ok]) / denom[ok]
    return out


def per_cell_nse_f1_combined(pred_4d, tgt, mask, thresholds_list, chunk=32):
    """One pass through time for ALL (lead, RP, cell) combinations.

    Replaces L*(1 + R) calls to per_cell_nse/per_cell_f1 with a single
    time-chunk loop. Returns:
      nse : (L, n_cells)        -- per (lead, cell) NSE; NaN if undefined.
      f1  : (L, n_rp, n_cells)  -- per (lead, rp, cell) F1; NaN if TP+FP+FN=0.

    pred_4d : (T, L, H, W) float32
    tgt     : (T, H, W)    float32
    thresholds_list : list of length R, each (H, W) float arrays.
    """
    T, L, H, W = pred_4d.shape
    R = len(thresholds_list)
    idx = np.flatnonzero(mask.ravel())
    n_cells = idx.size
    thr_stack = np.stack(
        [thr.ravel()[idx] for thr in thresholds_list], axis=0
    )  # (R, n_cells)

    # NSE accumulators. Target moments must be accumulated on the same
    # prediction-target pairs as the squared error. Each lead can have
    # different missing edge dates, so lead-independent target moments would
    # give the NSE numerator and denominator different temporal support.
    sum_g = np.zeros((L, n_cells), dtype=np.float64)
    sum_gg = np.zeros((L, n_cells), dtype=np.float64)
    sum_d2 = np.zeros((L, n_cells), dtype=np.float64)
    n_pg_valid = np.zeros((L, n_cells), dtype=np.int64)

    # F1 accumulators
    tp = np.zeros((L, R, n_cells), dtype=np.int64)
    fp = np.zeros((L, R, n_cells), dtype=np.int64)
    fn = np.zeros((L, R, n_cells), dtype=np.int64)

    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        # target chunk: (c, n_cells)
        g = tgt[t0:t1].reshape(t1 - t0, H * W)[:, idx]
        g_valid = np.isfinite(g)
        # target events: (R, c, n_cells)
        g_ev = (g[None, :, :] >= thr_stack[:, None, :]) & g_valid[None, :, :]

        for li in range(L):
            p = pred_4d[t0:t1, li].reshape(t1 - t0, H * W)[:, idx]
            p_valid = np.isfinite(p)
            both_valid = p_valid & g_valid
            n_pg_valid[li] += both_valid.sum(axis=0)
            g64 = np.where(both_valid, g.astype(np.float64), 0.0)
            sum_g[li] += g64.sum(axis=0)
            sum_gg[li] += (g64 * g64).sum(axis=0)
            # NSE: sum of squared diffs (masked to both_valid)
            d = np.where(both_valid, (p - g).astype(np.float64), 0.0)
            sum_d2[li] += (d * d).sum(axis=0)
            # F1: (R, c, n_cells) per-cell events
            p_ev = (p[None, :, :] >= thr_stack[:, None, :]) & p_valid[None, :, :]
            both_v3 = both_valid[None, :, :]
            tp[li] += (p_ev & g_ev).sum(axis=1)
            fp[li] += (p_ev & ~g_ev & both_v3).sum(axis=1)
            fn[li] += (~p_ev & g_ev & both_v3).sum(axis=1)

    # NSE
    mean_g = np.divide(sum_g, n_pg_valid, out=np.zeros_like(sum_g),
                       where=n_pg_valid > 0)
    var_g = sum_gg - n_pg_valid * mean_g * mean_g
    nse = np.full((L, n_cells), np.nan, dtype=np.float64)
    for li in range(L):
        ok = (n_pg_valid[li] >= 30) & (var_g[li] > 1e-9)
        nse[li, ok] = 1.0 - sum_d2[li, ok] / var_g[li, ok]

    # F1
    f1 = np.full((L, R, n_cells), np.nan, dtype=np.float64)
    denom = 2 * tp + fp + fn
    ok = denom > 0
    f1[ok] = (2.0 * tp[ok]) / denom[ok]
    return nse, f1


def _safe_dim(name):
    """Sanitize a subset display name for use as a NetCDF dim suffix."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", name)


def write_source_nc(out_path, source_name, target_path, target_var,
                    source_path, source_var, rps, lead_coords, subsets, nse, f1):
    """Write one per-source NetCDF with per-(lead, RP, subset) per-cell NSE + F1.

    Schema:
      dims  : lead_time     (length L),
              return_period (length R),
              cell_<subset> (one per subset; length = cells in that subset)
      vars  : nse_<subset>(lead_time, cell_<subset>)             [NSE doesn't depend on RP]
              f1_<subset>(lead_time, return_period, cell_<subset>)
              (f1 NaN where TP+FP+FN = 0; lead = -1 = mixed/unspecified)
      attrs : source_name, provenance
    """
    data_vars = {}
    coords = {
        "lead_time": np.asarray(lead_coords, dtype=np.int64),
        "return_period": np.asarray(rps, dtype=np.float32),
    }
    for csv_name, display_name in SUBSET_DISPLAY.items():
        dim = f"cell_{_safe_dim(display_name)}"
        # nse[csv_name] is (L, n_cells); f1[csv_name] is (L, R, n_cells)
        n_cells = nse[csv_name].shape[1]
        coords[dim] = np.arange(n_cells, dtype=np.int64)
        data_vars[f"nse_{_safe_dim(display_name)}"] = (
            ("lead_time", dim), nse[csv_name].astype(np.float32),
            {"long_name": f"per-cell NSE over the test year ({display_name})"},
        )
        data_vars[f"f1_{_safe_dim(display_name)}"] = (
            ("lead_time", "return_period", dim), f1[csv_name].astype(np.float32),
            {"long_name": f"per-cell F1 at GloFAS return-period thresholds ({display_name}); "
                          f"NaN where TP+FP+FN = 0"},
        )
    ds = xr.Dataset(data_vars=data_vars, coords=coords, attrs={
        "source_name": source_name,
        "target_file": os.path.abspath(target_path),
        "target_var": target_var,
        "source_file": os.path.abspath(source_path),
        "source_var": source_var,
        "subset_display_order": ",".join(SUBSET_DISPLAY[k] for k in SUBSET_DISPLAY),
        "mixed_lead_sentinel": MIXED_LEAD_SENTINEL,
        "created_by": "evaluate_splits.py",
    })
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    ds.to_netcdf(out_path)
    print(f"wrote {out_path}  ({len(lead_coords)} lead(s), {len(rps)} RP(s), "
          f"{len(SUBSET_DISPLAY)} subsets)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run_dir", default=None,
        help="Back-compat shortcut: infer --target + 3 --source flags from "
             "<run_dir>/daily_prognostics.nc",
    )
    parser.add_argument(
        "--target", default=None,
        help="Target NetCDF + var: PATH:VARNAME (e.g. .../daily_prognostics.nc:target_discharge). "
             "Ignored if --run_dir is given.",
    )
    parser.add_argument(
        "--source", action="append", default=None, type=parse_source_spec,
        help="Repeatable. NAME=PATH:VARNAME. Each source becomes one output NC. "
             "Ignored if --run_dir is given.",
    )
    parser.add_argument(
        "--csv", default=None,
        help="Write the aggregated metrics CSV (Tab. splits_f1 / splits_cont). "
             "Default: <run_dir>/evaluation_metrics_by_split.csv when --run_dir is set.",
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Write one NetCDF per source as <out_dir>/<source_name>_subset_metrics.nc "
             "(per-cell NSE + bootstrap-day F1, feeds paper/plot_subset_violins.py). "
             "Defaults to <run_dir> when --run_dir is given.",
    )
    # No --rp flag: the output NC always covers all 9 GloFAS return periods
    # so the plot script (and any other consumer) can pick any RP without
    # re-running evaluation.
    args = parser.parse_args()

    if args.run_dir is not None:
        nc_path = os.path.join(args.run_dir, "daily_prognostics.nc")
        if not os.path.exists(nc_path):
            sys.exit(f"ERROR: {nc_path} not found")
        args.target = f"{nc_path}:target_discharge"
        args.source = [(s, nc_path, f"{s}_discharge") for s in DEFAULT_SOURCES]
        if args.csv is None:
            args.csv = os.path.join(args.run_dir, "evaluation_metrics_by_split.csv")
        if args.out_dir is None:
            args.out_dir = args.run_dir
    if args.target is None or not args.source:
        sys.exit("Specify either --run_dir or both --target and at least one --source.")
    if args.csv is None and args.out_dir is None:
        sys.exit("Nothing to output. Pass --csv and/or --out_dir.")

    print(f"target: {args.target}")
    target, lat, lon, time, target_path, target_var = load_target(args.target)
    print(f"  grid: TIME={time.size}  LAT={lat.size}  LON={lon.size}")

    print("loading sources")
    source_meta = {}  # name -> (path, var, values_4d (T,L,H,W), lead_coords (L,))
    for name, path, var in args.source:
        print(f"  {name}: {path}:{var}", flush=True)
        values_4d, lead_coords = load_source(name, path, var, lat, lon, time)
        print(f"    shape={values_4d.shape}  leads={lead_coords.tolist()}")
        source_meta[name] = (path, var, values_4d, lead_coords)

    print("building subset masks")
    subsets = build_subset_masks_on_grid(xr.DataArray(lat), xr.DataArray(lon))
    for name, m in subsets.items():
        print(f"  {name:>14s}: {int(m.sum()):>7d} cells")

    # ---------- CSV branch (all 9 RPs, all 6 subsets, aggregated) ----------
    if args.csv:
        print(f"loading thresholds for {len(RETURN_PERIODS)} return periods")
        thresholds = load_thresholds_on_grid(xr.DataArray(lat),
                                             xr.DataArray(lon),
                                             RETURN_PERIODS)
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        print(f"writing {args.csv}")
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source", "lead_time", "subset", "return_period", "metric", "value"])
            for subset_name, mask in subsets.items():
                print(f"  subset={subset_name}  ({int(mask.sum())} cells)")
                for src_name, (_, _, pred_4d, lead_coords) in source_meta.items():
                    for li, lead in enumerate(lead_coords):
                        pred = pred_4d[:, li, :, :]
                        m = compute_metrics(pred, target, mask, thresholds)
                        if m is None:
                            print(f"    [skip] source={src_name} lead={int(lead)}: "
                                  f"no valid (cell, time) pairs")
                            continue
                        lead_label = int(lead)
                        for metric, val in m["continuous"].items():
                            w.writerow([src_name, lead_label, subset_name, "", metric, f"{val:.6f}"])
                        for rp, mm in m["categorical"].items():
                            for metric, val in mm.items():
                                if isinstance(val, int):
                                    w.writerow([src_name, lead_label, subset_name, rp, metric, val])
                                else:
                                    w.writerow([src_name, lead_label, subset_name, rp, metric, f"{val:.6f}"])
                        cat15 = (m["categorical"].get(1.5)
                                 or m["categorical"].get(2.0)
                                 or next(iter(m["categorical"].values())))
                        print(
                            f"    {src_name:>11s} lead={lead_label:>3d}: "
                            f"RMSE={m['continuous']['RMSE']:>10.3f}  "
                            f"KGE={m['continuous']['KGE']:>6.3f}  "
                            f"F1@first={cat15['F1']:>6.3f}"
                        )

    # ---------- out_dir branch (per-source NetCDFs) ----------
    if args.out_dir:
        rps = list(RETURN_PERIODS)
        print(f"loading thresholds for rp={rps}")
        thresholds = load_thresholds_on_grid(xr.DataArray(lat),
                                             xr.DataArray(lon),
                                             rps)
        thr_list = [thresholds[rp] for rp in rps]
        for src_name, (src_path, src_var, pred_4d, lead_coords) in source_meta.items():
            # nse_by_subset[csv_name]  is (L, n_cells)
            # f1_by_subset[csv_name]   is (L, n_rps, n_cells)
            nse_by_subset = {csv_name: None for csv_name in SUBSET_DISPLAY}
            f1_by_subset = {csv_name: None for csv_name in SUBSET_DISPLAY}
            for csv_name in SUBSET_DISPLAY:
                mask = subsets[csv_name]
                n_cells = int(mask.sum())
                print(f"  {src_name:>14s} {csv_name:>14s}: per-cell NSE + F1 "
                      f"(leads={lead_coords.tolist()}, RPs={rps}, {n_cells} cells) ...",
                      flush=True)
                nse_stack, f1_stack = per_cell_nse_f1_combined(
                    pred_4d, target, mask, thr_list
                )
                nse_by_subset[csv_name] = nse_stack
                f1_by_subset[csv_name] = f1_stack
            out_path = os.path.join(args.out_dir, f"{src_name}_subset_metrics.nc")
            write_source_nc(out_path, src_name, target_path, target_var,
                            src_path, src_var, rps, lead_coords,
                            subsets, nse_by_subset, f1_by_subset)

    print("done")


if __name__ == "__main__":
    main()
