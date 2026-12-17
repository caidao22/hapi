# Example usage:
#   python3 data/data_preprocess_512_1152.py --data_root /path/to/processed \
#       --era5_dir /path/to/ERA5-Land --glofas_dir /path/to/GloFAS
#   python3 data/data_preprocess_512_1152.py --date_range 202302-202304 --output_dir 5km_small
#
# --data_root, --era5_dir and --glofas_dir fall back to the HAPI_DATA_ROOT,
# HAPI_ERA5_DIR and HAPI_GLOFAS_DIR environment variables.

import numpy as np
import xarray as xr
import xesmf as xe  # for regridding
import time
from concurrent.futures import ProcessPoolExecutor
import os
import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--date_range", type=str, default="2005-2024",
                    help="Date range: YYYY-YYYY (e.g. 2023-2024) or YYYYMM-YYYYMM (e.g. 202301-202305)")
parser.add_argument("--output_dir", type=str, default="5km",
                    help="Subdirectory name under --data_root")
parser.add_argument("--data_root", type=str, default=os.environ.get("HAPI_DATA_ROOT"),
                    help="Root for processed output (env: HAPI_DATA_ROOT)")
parser.add_argument("--era5_dir", type=str, default=os.environ.get("HAPI_ERA5_DIR"),
                    help="ERA5-Land GRIB root, laid out as <var>/<var>_<year>.grib (env: HAPI_ERA5_DIR)")
parser.add_argument("--glofas_dir", type=str, default=os.environ.get("HAPI_GLOFAS_DIR"),
                    help="GloFAS reanalysis GRIB root, laid out as <var>/<var>_<year>.grib (env: HAPI_GLOFAS_DIR)")
parser.add_argument(
    "--era5_variables",
    nargs="*",
    default=None,
    help="ERA5 variable names to preprocess. Use 'all' to export every variable found in the first requested year.",
)
parser.add_argument(
    "--streamflow_variables",
    nargs="*",
    default=None,
    help="GloFAS variable names to preprocess. Use 'all' to export every variable found in the first requested year.",
)
parser.add_argument(
    "--skip_dem",
    action="store_true",
    help="Skip DEM preprocessing.",
)
parser.add_argument(
    "--skip_uparea",
    action="store_true",
    help="Skip UPAREA preprocessing.",
)
parser.add_argument(
    "--skip_meta",
    action="store_true",
    help="Skip date/lat/lon metadata export.",
)
parser.add_argument(
    "--era5_workers",
    type=int,
    default=1,
    help="Number of parallel ERA5 worker processes. Use 1 to avoid GRIB/regridding memory pressure.",
)
parser.add_argument(
    "--streamflow_workers",
    type=int,
    default=None,
    help="Number of parallel streamflow worker processes. Defaults to one per selected variable.",
)
args = parser.parse_args()
for _flag, _env in (("data_root", "HAPI_DATA_ROOT"), ("era5_dir", "HAPI_ERA5_DIR"), ("glofas_dir", "HAPI_GLOFAS_DIR")):
    if not getattr(args, _flag):
        parser.error(f"--{_flag} is required (or set {_env})")

# Parse date range — supports YYYY-YYYY or YYYYMM-YYYYMM
date_start_str, date_end_str = args.date_range.split("-")
if len(date_start_str) == 4:  # year only, e.g. 2023
    date_start = pd.Timestamp(f"{date_start_str}-01-01")
else:  # year+month, e.g. 202301
    date_start = pd.Timestamp(f"{date_start_str[:4]}-{date_start_str[4:6]}-01")
if len(date_end_str) == 4:  # year only, e.g. 2024
    date_end = pd.Timestamp(f"{date_end_str}-12-31")
else:  # year+month, e.g. 202305
    date_end = pd.Timestamp(f"{date_end_str[:4]}-{date_end_str[4:6]}-01") + pd.offsets.MonthEnd(0)
start_year = date_start.year
end_year = date_end.year
years_list = list(range(start_year, end_year + 1))
date_range_label = args.date_range

# Whether a field is accumulated or instantaneous is DECLARED BY THE GRIB, in
# the `stepType` key. Read that rather than guessing. The original defect here
# inferred "accumulated" from "has a step dimension", which is a property of
# how the file is laid out, not of what the field means: ERA5-Land ships
# 2m_temperature with 24 hourly steps but it is a state, so it fell into the
# decumulation branch and what got stored was the step-24 snapshot (00 UTC,
# late afternoon over CONUS) rather than the daily mean -- a +2.9 K bias with
# a 39% inflated standard deviation, and plausible enough to survive 20 years.
STEP_TYPE_ACCUM = "accum"
STEP_TYPE_INSTANT = "instant"


def resolve_step_type(varname, da):
    """Return 'accum' or 'instant' from the GRIB's own declaration.

    Raises rather than defaulting. An absent or unrecognised stepType means we
    do not know how to aggregate the field, and guessing is exactly what
    produced the 2m_temperature defect. Silence on an unknown type would put
    a plausible-looking but wrong array on disk.
    """
    step_type = da.attrs.get("GRIB_stepType")
    if step_type is None:
        raise ValueError(
            f"{varname}: GRIB_stepType is absent, so whether the field is "
            f"accumulated or instantaneous cannot be determined. Inspect the "
            f"source; do not infer it from the array shape."
        )
    if step_type not in (STEP_TYPE_ACCUM, STEP_TYPE_INSTANT):
        raise ValueError(
            f"{varname}: unhandled GRIB_stepType {step_type!r} (expected "
            f"{STEP_TYPE_ACCUM!r} or {STEP_TYPE_INSTANT!r}). Aggregation for "
            f"this type is not implemented."
        )
    return step_type

DEFAULT_ERA5_VARIABLES = [
    "runoff",
    "total_precipitation",
    "total_evaporation",
    "volumetric_soil_water_layer_1",
    "surface_solar_radiation_downwards",
    "2m_temperature",
]
DEFAULT_STREAMFLOW_VARIABLES = [
    "river_discharge_in_the_last_24_hours",
    "runoff_water_equivalent",
    "snow_depth_water_equivalent",
    "soil_wetness_index",
]

# Physical bounds for the stored array, by variable. None = unbounded.
# Must agree with physical_min/physical_max in the YAML variable config,
# which drives rollout clipping.
#
# SWI is bounded [0, 1] by construction. Its ~1e-8 negative floor in the GRIB
# is float32 cancellation in the producer, not a real sub-wilting-point state.
PHYSICAL_BOUNDS = {
    "soil_wetness_index": (0.0, 1.0),
}


def apply_physical_bounds(varname, data):
    """Clamp ``data`` to ``varname``'s declared bounds, in place.

    Reports rather than clamping silently: firing widely means the bound is
    wrong or the source changed. ``out=data`` avoids copying a ~17 GB array.
    """
    lo, hi = PHYSICAL_BOUNDS.get(varname, (None, None))
    if lo is None and hi is None:
        return data
    n_lo = int((data < lo).sum()) if lo is not None else 0
    n_hi = int((data > hi).sum()) if hi is not None else 0
    if n_lo or n_hi:
        worst_lo = float(data.min()) if n_lo else float("nan")
        worst_hi = float(data.max()) if n_hi else float("nan")
        print(
            f"[{varname}] clamping to [{lo}, {hi}]: "
            f"{n_lo} below (min={worst_lo:.6g}), "
            f"{n_hi} above (max={worst_hi:.6g})",
            flush=True,
        )
    else:
        print(f"[{varname}] already within [{lo}, {hi}]; no clamp applied", flush=True)
    return np.clip(data, lo, hi, out=data)

folder_path = os.path.join(args.data_root, args.output_dir)
if not os.path.exists(folder_path):
    os.makedirs(folder_path)
#####################
#  setting parameters
#####################
n = 24  # step size in the data
# US range
# long [-113, -55] lat [50, 25]
# Subgrid we select from the GloFAS grid
#       Range               Index in GloFAS data    Points
# lon  [-124.925, -67.375]  0:1152                    1152
# lat  [49.975,    24.425]  0:512                   512
lon_start, lon_end = -124.925, -67.375
# Shift the CONUS window 3 degrees south while preserving the 512-point grid.
lat_start, lat_end = 49.975, 24.425
eps = 1e-5  # small value to include the boundary points


def regrid_to_glofas(ds, _cache={}):
    """Regrid to GloFAS target grid, caching the regridder per source grid shape."""
    src_key = (ds.sizes.get("latitude"), ds.sizes.get("longitude"))
    if src_key not in _cache:
        target_grid = xr.Dataset(
            {
                "longitude": (["longitude"], np.arange(lon_start, lon_end + 0.05, 0.05)),  # step = 0.1
                "latitude": (["latitude"], np.arange(lat_start, lat_end - 0.05, -0.05)),  # step = -0.1 (north → south)
            }
        )
        _cache[src_key] = xe.Regridder(ds, target_grid, method="bilinear")
    return _cache[src_key](ds)


def LeapYearsBefore(year):
    # including year itself
    return year // 4 - year // 100 + year // 400


nleapyears = LeapYearsBefore(end_year) - LeapYearsBefore(start_year - 1)


###################
#  process DEM data (todo)
###################
def process_dem():
    df = pd.read_csv("./USGS_5KM_DEM.csv", index_col=0, header=0)
    df.columns = df.columns.astype(float)
    da = xr.DataArray(
        df.values,
        coords={"latitude": df.index.values, "longitude": df.columns.values},
        dims=["latitude", "longitude"]
    )
    eps=1e-5
    da = da.sel(longitude=slice(lon_start-eps, lon_end+eps), latitude=slice(lat_start+eps, lat_end-eps))
    dem_data = np.nan_to_num(da.data)  # (H, W) — static, no time tiling
    dem_data = np.where(dem_data < -1e5, 0, dem_data)  # clamp fill values (e.g., -999999) to 0
    np.save(
        f"{folder_path}/dem_{n}hr_{date_range_label}.npy",
        dem_data.astype(np.float32),
    )


######################
#  process UPAREA data
######################
def process_uparea():
    ds = xr.open_dataset("uparea_glofas_v4_0.nc")
    ds = ds.sel(
        longitude=slice(lon_start - eps, lon_end + eps),
        latitude=slice(lat_start + eps, lat_end - eps),
    )  # add small value eps to include the boundary points
    uparea_data = np.nan_to_num(ds["uparea"].data)  # (H, W) — static, no time tiling
    np.save(
        f"{folder_path}/uparea_{n}hr_{date_range_label}.npy",
        uparea_data.astype(np.float32),
    )


#########################
#  process ERA5-Land data
#########################
def process_era5_variable(varname):
    pid = os.getpid()
    print(f"[{varname}] pid={pid} starting ({len(years_list)} years)", flush=True)
    data_list = []
    try:
        for yi, year in enumerate(years_list):
            t0 = time.time()
            print(f"[{varname}] loading year {year} ({yi+1}/{len(years_list)})...", flush=True)
            ds1 = xr.load_dataset(
                f"{args.era5_dir}/{varname}/{varname}_{year}.grib",
                engine="cfgrib",
                decode_timedelta=True,
            )
            try:
                ds1 = regrid_to_glofas(ds1)
                # Compute the time slice for this year, clamped to the requested date range
                year_slice_start = max(date_start, pd.Timestamp(f"{year}-01-01"))
                year_slice_end = min(date_end, pd.Timestamp(f"{year}-12-31"))
                # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
                for var in ds1.data_vars:
                    ds1_slice = ds1[var].sel(
                        time=slice(str(year_slice_start.date()), str(year_slice_end.date()))
                    ).load()
                    # Layout (does the array carry a step axis?) and semantics
                    # (is the field accumulated?) are independent questions. The
                    # first is a property of the array; the second the GRIB tells
                    # us. Conflating them is what broke 2m_temperature.
                    has_step = ds1_slice.data.ndim == 4
                    accumulated = (
                        resolve_step_type(varname, ds1[var]) == STEP_TYPE_ACCUM
                    )
                    if has_step and accumulated:
                        # steps 1..n accumulate from 00 UTC and reset daily, so the
                        # step-n value IS the daily total
                        ds1_slice_data = np.diff(
                            ds1_slice.data[:, n - 1 :: n, :, :], axis=1, prepend=0
                        )  # must be one liner, there is a bug if done with multiple steps
                    elif has_step:
                        # instantaneous field carried on a step axis: average it
                        ds1_slice_data = np.nanmean(
                            ds1_slice.data, axis=1, keepdims=True
                        )
                    elif accumulated:
                        raise ValueError(
                            f"{varname} is declared accumulated but its file has no "
                            f"step dimension; summing a flattened hourly axis is not "
                            f"implemented. Check the source before assuming a rule."
                        )
                    else:
                        ds1_slice_data = np.nanmean(
                            ds1_slice.data.reshape(
                                 -1, n, ds1_slice.data.shape[1], ds1_slice.data.shape[2]
                             ),
                             axis=1,
                        )
                    data3d = ds1_slice_data.reshape(
                        -1, ds1_slice_data.shape[-2], ds1_slice_data.shape[-1]
                    )  # flatten time and (possible) step dimensions
                    # Clip numerical noise only. Physically signed fields (ERA5-Land
                    # evaporation is negative by convention) are orders of magnitude
                    # more negative than the roundoff decumulation leaves behind
                    # (regridding cannot: its output is a convex combination).
                    worst = np.nanmin(data3d)
                    if worst < 0:
                        if worst < -1e-4 * np.nanmax(np.abs(data3d)):
                            print(f"[{varname}] keeping physical negatives (min={worst:.4g})", flush=True)
                        else:
                            data3d = data3d.clip(0)
                    elapsed = time.time() - t0
                    print(f"[{varname}] year {year} var {var} max={np.nanmax(data3d):.4g} ({elapsed:.1f}s)", flush=True)
                    data_list.append(np.asarray(np.nan_to_num(data3d), dtype=np.float32))
            finally:
                ds1.close()
    except Exception as exc:
        print(f"[{varname}] failed: {type(exc).__name__}: {exc}", flush=True)
        raise
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    del data_list
    # Already float32 per year (see the cast above).
    data_all = apply_physical_bounds(varname, data_all)
    np.save(
        f"{folder_path}/{varname}_{n}hr_{date_range_label}.npy",
        data_all,
    )
    print(f"[{varname}] done, shape={data_all.shape}", flush=True)

####################
#  process meta data
####################
def process_meta(varname):
    dates_list = []
    for yi, year in enumerate(years_list):
        print(f"[meta] loading year {year} ({yi+1}/{len(years_list)})...", flush=True)
        ds1 = xr.open_dataset(
            f"{args.era5_dir}/{varname}/{varname}_{year}.grib",
            engine="cfgrib",
            decode_timedelta=True,
        )
        year_slice_start = max(date_start, pd.Timestamp(f"{year}-01-01"))
        year_slice_end = min(date_end, pd.Timestamp(f"{year}-12-31"))
        # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(str(year_slice_start.date()), str(year_slice_end.date()))
            )
            if ds1_slice.step.ndim != 0:
                dates_one_year = [
                    x + y
                    for x in ds1_slice.time.values
                    for y in ds1_slice.step.values[::n] - ds1_slice.step.values[0]
                ]
            else:
                dates_one_year = ds1_slice.time.values[::n]
            dates_list.append(dates_one_year)
            break
        ds1.close()
    lon = np.arange(lon_start, lon_end + 0.05, 0.05)  # step = 0.1
    lat = np.arange(lat_start, lat_end - 0.05, -0.05)  # step = -0.1 (north → south)
    date = np.concatenate(dates_list)
    np.save(f"{folder_path}/date_{n}hr_{date_range_label}.npy", date)
    np.save(
        f"{folder_path}/lat_{n}hr_{date_range_label}.npy",
        lat.astype(np.float32),
    )
    np.save(
        f"{folder_path}/lon_{n}hr_{date_range_label}.npy",
        lon.astype(np.float32),
    )

def sanity_check(varname):
    data_np = np.load(
        f"{folder_path}/{varname}_{n}hr_{date_range_label}.npy",
    )
    print(f"{varname} {data_np.shape} max={np.max(data_np)}")


def resolve_variables(cli_variables, default_variables, base_dir):
    if cli_variables is None:
        return default_variables
    if len(cli_variables) == 1 and cli_variables[0].lower() == "all":
        first_year = years_list[0]
        available_files = sorted(
            entry[:-5]
            for entry in os.listdir(base_dir)
            if entry.endswith(f"_{first_year}.grib")
        )
        if not available_files:
            raise ValueError(
                f"No variable files found in {base_dir} for year {first_year}"
            )
        return available_files
    return cli_variables

###########################
#  process stream flow data
###########################
def process_streamflow_variable(varname):
    pid = os.getpid()
    print(f"[{varname}] pid={pid} starting ({len(years_list)} years)", flush=True)
    data_list = []
    for yi, year in enumerate(years_list):
        t0 = time.time()
        print(f"[{varname}] loading year {year} ({yi+1}/{len(years_list)})...", flush=True)
        ds1 = xr.load_dataset(
            f"{args.glofas_dir}/{varname}/{varname}_{year}.grib",
            engine="cfgrib",
            decode_timedelta=False,
        )
        ds1['longitude'] = (ds1['longitude'] + 180.0) % 360.0 - 180.0 # norammly should be sorted after this.
        ds1 = ds1.sel(
            longitude=slice(lon_start - eps, lon_end + eps),
            latitude=slice(lat_start + eps, lat_end - eps),
        )  # add small value eps to include the boundary points
        year_slice_start = max(date_start, pd.Timestamp(f"{year}-01-01"))
        year_slice_end = min(date_end, pd.Timestamp(f"{year}-12-31"))
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(str(year_slice_start.date()), str(year_slice_end.date()))
            )
            data3d = ds1_slice.values
            elapsed = time.time() - t0
            print(f"[{varname}] year {year} shape={data3d.shape} ({elapsed:.1f}s)", flush=True)
            data_list.append(np.nan_to_num(data3d))  # masked_invalid
        ds1.close()
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    del data_list
    # Cast before clamping so the invariant holds for the stored dtype.
    # asarray, not astype: no copy if the GRIB already decoded to float32.
    data_all = np.asarray(data_all, dtype=np.float32)
    data_all = apply_physical_bounds(varname, data_all)
    np.save(
        f"{folder_path}/{varname}_{n}hr_{date_range_label}.npy",
        data_all,
    )
    print(f"[{varname}] done, shape={data_all.shape}", flush=True)


if __name__ == "__main__":
    era5_variables = resolve_variables(
        args.era5_variables,
        DEFAULT_ERA5_VARIABLES,
        args.era5_dir,
    )
    streamflow_variables = resolve_variables(
        args.streamflow_variables,
        DEFAULT_STREAMFLOW_VARIABLES,
        args.glofas_dir,
    )
    if not args.skip_dem:
        process_dem()
    if not args.skip_uparea:
        process_uparea()
    if not args.skip_meta and era5_variables:
        process_meta(era5_variables[0])

    if era5_variables:
        era5_workers = max(1, min(args.era5_workers, len(era5_variables)))
        print(f"[era5] variables={era5_variables} workers={era5_workers}", flush=True)
        with ProcessPoolExecutor(max_workers=era5_workers) as pool:
            list(pool.map(process_era5_variable, era5_variables))
    if streamflow_variables:
        streamflow_workers = args.streamflow_workers or len(streamflow_variables)
        streamflow_workers = max(1, min(streamflow_workers, len(streamflow_variables)))
        print(f"[streamflow] variables={streamflow_variables} workers={streamflow_workers}", flush=True)
        with ProcessPoolExecutor(max_workers=streamflow_workers) as pool:
            list(pool.map(process_streamflow_variable, streamflow_variables))
