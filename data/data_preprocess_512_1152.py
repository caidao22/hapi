# Example usage:
#   python3 data/data_preprocess_512_1152.py
#   python3 data/data_preprocess_512_1152.py --date_range 202302-202304 --output_dir 5km_small

import numpy as np
import xarray as xr
import xesmf as xe  # for regridding
from tqdm import tqdm
from multiprocessing import Pool, set_start_method
import os
import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--date_range", type=str, default="2005-2024",
                    help="Date range: YYYY-YYYY (e.g. 2023-2024) or YYYYMM-YYYYMM (e.g. 202301-202305)")
parser.add_argument("--output_dir", type=str, default="5km",
                    help="Subdirectory name under /lcrc/project/generative_hydrology/hongzh/")
parser.add_argument(
    "--era5_variables",
    nargs="*",
    default=None,
    help="ERA5 variable names to preprocess. Use 'all' to export every variable found in the first requested year.",
)
parser.add_argument(
    "--streamflow_variables",
    nargs="+",
    default=None,
    help="LIS/GloFAS variable names to preprocess. Use 'all' to export every variable found in the first requested year.",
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
args = parser.parse_args()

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

folder_path = f"/lcrc/project/generative_hydrology/hongzh/{args.output_dir}/"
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


def regrid_to_glofas(ds):
    lon_new = np.arange(lon_start, lon_end + 0.05, 0.05)  # step = 0.1
    lat_new = np.arange(lat_start, lat_end - 0.05, -0.05)  # step = -0.1 (north → south)
    target_grid = xr.Dataset(
        {
            "longitude": (["longitude"], lon_new),
            "latitude": (["latitude"], lat_new),
        }
    )
    regridder = xe.Regridder(ds, target_grid, method="bilinear")
    ds_regrid = regridder(ds)
    return ds_regrid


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
    print(f"Process {pid} is processing {varname}")
    data_list = []
    for year in tqdm(years_list, leave=False):
        ds1 = xr.load_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{varname}/{varname}_{year}.grib",
            engine="cfgrib",
            decode_timedelta=True,
        )
        ds1 = regrid_to_glofas(ds1)
        # Compute the time slice for this year, clamped to the requested date range
        year_slice_start = max(date_start, pd.Timestamp(f"{year}-01-01"))
        year_slice_end = min(date_end, pd.Timestamp(f"{year}-12-31"))
        # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(str(year_slice_start.date()), str(year_slice_end.date()))
            ).load()
            if (
                ds1_slice.data.ndim == 4
            ):  # data with step (1-24) are accumulated hourly and reset daily
                # decumulate data to every n hours
                ds1_slice_data = np.diff(
                    ds1_slice.data[:, n - 1 :: n, :, :], axis=1, prepend=0
                )  # must be one liner, there is a bug if done with multiple steps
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
            if varname != "2m_temperature" and np.nanmin(data3d) < 0:
                print(f"Clipping negative values for {varname} year {year}")
                data3d = data3d.clip(0)
            print(f"    year {year} var {var} max {np.nanmax(data3d)}")
            data_list.append(np.nan_to_num(data3d))  # masked_invalid
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    np.save(
        f"{folder_path}/{varname}_{n}hr_{date_range_label}.npy",
        data_all.astype(np.float32),
    )

####################
#  process meta data
####################
def process_meta(varname):
    dates_list = []
    for year in tqdm(years_list, leave=False):
        ds1 = xr.open_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{varname}/{varname}_{year}.grib",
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
    data_list = []
    for year in tqdm(years_list, leave=False):
        ds1 = xr.load_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/LIS/{varname}/{varname}_{year}.grib",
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
            print(data3d.shape)
            data_list.append(np.nan_to_num(data3d))  # masked_invalid
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    np.save(
        f"{folder_path}/{varname}_{n}hr_{date_range_label}.npy",
        data_all.astype(np.float32),
    )


if __name__ == "__main__":
    era5_variables = resolve_variables(
        args.era5_variables,
        DEFAULT_ERA5_VARIABLES,
        "/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA",
    )
    streamflow_variables = resolve_variables(
        args.streamflow_variables,
        DEFAULT_STREAMFLOW_VARIABLES,
        "/lcrc/project/generative_hydrology/flood_model/data/LIS",
    )
    if not args.skip_dem:
        process_dem()
    if not args.skip_uparea:
        process_uparea()
    if not args.skip_meta and era5_variables:
        process_meta(era5_variables[0])

    set_start_method("spawn", force=True)
    if era5_variables:
        with Pool(processes=max(1, len(era5_variables)//2)) as pool:
            pool.map(process_era5_variable, era5_variables)
    if streamflow_variables:
        with Pool(processes=len(streamflow_variables)) as pool:
            pool.map(process_streamflow_variable, streamflow_variables)
