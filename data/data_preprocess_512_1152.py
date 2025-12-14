import numpy as np
import xarray as xr
import xesmf as xe  # for regridding
from tqdm import tqdm
from multiprocessing import Pool, set_start_method
import os
import pandas as pd

folder_path = "/lcrc/project/generative_hydrology/hongzh/5km/"
if not os.path.exists(folder_path):
    os.makedirs(folder_path)
#####################
#  setting parameters
#####################
n = 24  # step size in the data
years = 20  # range of the data
start_year = 2005
# US range
# long [-113, -55] lat [50, 25]
# Subgrid we select from the GloFAS grid
#       Range               Index in GloFAS data    Points
# lon  [-124.925, -67.375]  0:1152                    1152
# lat  [52.975,    27.425]  0:512                   512
lon_start, lon_end = -124.925, -67.375
lat_start, lat_end = 52.975, 27.425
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


nleapyears = LeapYearsBefore(start_year + years - 1) - LeapYearsBefore(start_year - 1)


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
    dem_data = np.nan_to_num(da.data)
    dem_data = np.tile(
        dem_data, (24 // n * (years * 365 + nleapyears), 1, 1)
    )  # leap year has 366 days, 2008 is the first leap year in the selected time interval
    np.save(
        f"{folder_path}/dem_{n}hr_{start_year}-{start_year+years-1}.npy",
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
    uparea_data = np.tile(
        np.nan_to_num(ds["uparea"].data), (24 // n * (years * 365 + nleapyears), 1, 1)
    )  # leap year has 366 days, 2008 is the first leap year in the selected time interval
    np.save(
        f"{folder_path}/uparea_{n}hr_{start_year}-{start_year+years-1}.npy",
        uparea_data.astype(np.float32),
    )


#########################
#  process ERA5-Land data
#########################
def process_era5_variable(varname):
    pid = os.getpid()
    print(f"Process {pid} is processing {varname}")
    data_list = []
    for i in tqdm(range(years), leave=False):
        ds1 = xr.load_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{varname}/{varname}_{start_year+i}.grib",
            engine="cfgrib",
            decode_timedelta=True,
        )
        ds1 = regrid_to_glofas(ds1)
        # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(f"{start_year+i}-01-01", f"{start_year+i}-12-31")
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
                print(f"Clipping negative values for {varname} year {start_year+i}")
                data3d = data3d.clip(0)
            print(f"    year {i} var {var} max {np.nanmax(data3d)}")
            data_list.append(np.nan_to_num(data3d))  # masked_invalid
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    np.save(
        f"{folder_path}/{varname}_{n}hr_{start_year}-{start_year+years-1}.npy",
        data_all.astype(np.float32),
    )

####################
#  process meta data
####################
def process_meta(varname):
    dates_list = []
    for i in tqdm(range(years), leave=False):
        ds1 = xr.open_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{varname}/{varname}_{start_year+i}.grib",
            engine="cfgrib",
            decode_timedelta=True,
        )
        # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(f"{start_year+i}-01-01", f"{start_year+i}-12-31")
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
    np.save(f"{folder_path}/date_{n}hr_{start_year}-{start_year+years-1}.npy", date)
    np.save(
        f"{folder_path}/lat_{n}hr_{start_year}-{start_year+years-1}.npy",
        lat.astype(np.float32),
    )
    np.save(
        f"{folder_path}/lon_{n}hr_{start_year}-{start_year+years-1}.npy",
        lon.astype(np.float32),
    )

def sanity_check(varname):
    data_np = np.load(
        f"{folder_path}/{varname}_{n}hr_{start_year}-{start_year+years-1}.npy",
    )
    print(f"{varname} {data_np.shape} max={np.max(data_np)}")

###########################
#  process stream flow data
###########################
def process_streamflow_variable(varname):
    data_list = []
    for i in tqdm(range(years), leave=False):
        ds1 = xr.load_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/LIS/{varname}/{varname}_{start_year+i}.grib",
            engine="cfgrib",
            decode_timedelta=False,
        )
        ds1['longitude'] = (ds1['longitude'] + 180.0) % 360.0 - 180.0 # norammly should be sorted after this.
        ds1 = ds1.sel(
            longitude=slice(lon_start - eps, lon_end + eps),
            latitude=slice(lat_start + eps, lat_end - eps),
        )  # add small value eps to include the boundary points
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(f"{start_year+i}-01-01", f"{start_year+i}-12-31")
            )
            data3d = ds1_slice.values
            print(data3d.shape)
            data_list.append(np.nan_to_num(data3d))  # masked_invalid
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    np.save(
        f"{folder_path}/{varname}_{n}hr_{start_year}-{start_year+years-1}.npy",
        data_all.astype(np.float32),
    )


if __name__ == "__main__":
    process_dem()
    import sys;sys.exit()
    process_uparea()
    process_meta("runoff")

    set_start_method("spawn", force=True)
    era5_variables = [
        "runoff",
        "total_precipitation",
        "total_evaporation",
        "volumetric_soil_water_layer_1",
        "surface_solar_radiation_downwards",
        "2m_temperature",
    ]
   #  with Pool(processes=len(era5_variables)) as pool:
   #      results = pool.map(process_era5_variable, era5_variables)
    glofas_variables = [
        "river_discharge_in_the_last_24_hours",
        "runoff_water_equivalent",
        "snow_depth_water_equivalent",
        "soil_wetness_index",
    ]
    with Pool(processes=len(glofas_variables)) as pool:
        pool.map(process_streamflow_variable, glofas_variables)
