import numpy as np
import xarray as xr
import xesmf as xe # for regridding
import matplotlib.pyplot as plt
import pygrib
import imageio
from tqdm import tqdm
import cartopy.crs as ccrs
import cartopy
import os
import pandas as pd
import sys

save_extra_info = True
regional_data = True  # George are: 64:128, 320:384

folder_path = "/lcrc/project/generative_hydrology/hongzh"
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

load_variables = [
    "runoff",
    "total_precipitation",
    "total_evaporation",
    "volumetric_soil_water_layer_1",
    "surface_solar_radiation_downwards",
    "2m_temperature",
]

n = 24  # step size in the data
years = 19  # range of the data
start_year = 2005

# US range
# long [-113, -55] lat [50, 25]
#
#       Range      Index    Points  Selection
# lon  [-125, -66]  0:576     576   [-125, -67.5]
# lat  [53,    24]  30:286    256   [50,    24.5]

###################
#  process DEM data
###################
def LeapYearsBefore(year):
    # including year itself
    return year // 4 - year // 100 + year // 400


nleapyears = LeapYearsBefore(start_year + years - 1) - LeapYearsBefore(start_year - 1)

dem_data = np.nan_to_num(pd.read_csv("./dem_data.csv", header=None).to_numpy())
if regional_data:
    dem_data = np.tile(
        dem_data[30:286, :576], (24 // n * (years * 365 + nleapyears), 1, 1)
    )  # leap year has 366 days, 2008 is the first leap year in the selected time interval
else:
    dem_data = np.title(dem_data, (24 // n * (years * 365 + nleapyears), 1, 1))
np.save(
    f"{folder_path}/dem_{n}hr_{start_year}-{start_year+years-1}.npy",
    dem_data.astype(np.float32),
)

######################
#  process UPAREA data
######################
ds = xr.open_dataset("uparea_glofas_v4_0.nc")
print(ds)
# Target grid
lon_new = np.arange(-180, 180, 0.1)   # step = 0.1
lat_new = np.arange(90, -60, -0.1)    # step = -0.1 (north → south)
target_grid = xr.Dataset(
    {
        "lon": (["lon"], lon_new),
        "lat": (["lat"], lat_new),
    }
)
regridder = xe.Regridder(ds, target_grid, method="bilinear")
ds_regrid = regridder(ds)
ds = ds_regrid.sel(lon=slice(-125.001, -67.5), lat=slice(50.001, 24.5)) # add small value 0.001 to include the boundary points
if regional_data:
    uparea_data = np.tile(np.nan_to_num(ds["uparea"].data), (24 // n * (years * 365 + nleapyears), 1, 1))  # leap year has 366 days, 2008 is the first leap year in the selected time interval
else:
    uparea_data = np.title(np.nan_to_num(ds["uparea"].data), (24 // n * (years * 365 + nleapyears), 1, 1))
np.save(
    f"{folder_path}/uparea_{n}hr_{start_year}-{start_year+years-1}.npy",
    uparea_data.astype(np.float32),
)

#########################
#  process ERA5-Land data
#########################
for k in tqdm(range(len(load_variables))):
    data_list = []
    dates_list = []
    for i in tqdm(range(years), leave=False):
        ds1 = xr.load_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{load_variables[k]}/{load_variables[k]}_{start_year+i}.grib",
            engine="cfgrib",
        )
        # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(f"{start_year+i}-01-01", f"{start_year+i}-12-31")
            )
            ds1_slice_data = ds1_slice.data
            if (
                ds1_slice_data.ndim == 4
            ):  # data with step (1-24) are accumulated hourly and reset daily
                # decumulate data to every n hours
                ds1_slice_data = np.diff(
                    ds1_slice.data[:, n - 1 :: n, :, :], axis=1, prepend=0
                )  # must be one liner, there is a bug if done with multiple steps
            else:
                ds1_slice_data = np.nanmean(
                    ds1_slice.data.reshape(
                        -1, n, ds1_slice_data.shape[1], ds1_slice_data.shape[2]
                    ),
                    axis=1,
                )
            data3d = ds1_slice_data.reshape(
                -1, ds1_slice_data.shape[-2], ds1_slice_data.shape[-1]
            )  # flatten time and (possible) step dimensions
            if load_variables[k] != "2m_temperature" and np.nanmin(data3d) < 0:
                print(
                    f"Clipping negative values for {load_variables[k]} year {start_year+i}"
                )
                data3d = data3d.clip(0)
            print(data3d.shape)
            if regional_data:
                data_list.append(
                    np.nan_to_num(data3d[:, 30:286, :576])
                )  # masked_invalid
            else:
                data_list.append(np.nan_to_num(data3d))  # masked_invalid

            if save_extra_info:
                if ds1_slice.step.ndim != 0:
                    dates_one_year = [
                        x + y
                        for x in ds1_slice.time.values
                        for y in ds1_slice.step.values[::n] - ds1_slice.step.values[0]
                    ]
                else:
                    dates_one_year = ds1_slice.time.values[::n]
                dates_list.append(dates_one_year)
    if save_extra_info:
        save_extra_info = False
        if regional_data:
            lat = ds1_slice.latitude.values[30:286]
            lon = ds1_slice.longitude.values[:576]
        else:
            lat = ds1_slice.latitude.values
            lon = ds1_slice.longitude.values
        date = np.concatenate(dates_list)
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    if dates_list:
        np.save(f"{folder_path}/date_{n}hr_{start_year}-{start_year+years-1}.npy", date)
        np.save(
            f"{folder_path}/lat_{n}hr_{start_year}-{start_year+years-1}.npy",
            lat.astype(np.float32),
        )
        np.save(
            f"{folder_path}/lon_{n}hr_{start_year}-{start_year+years-1}.npy",
            lon.astype(np.float32),
        )
    np.save(
        f"{folder_path}/{load_variables[k]}_{n}hr_{start_year}-{start_year+years-1}.npy",
        data_all.astype(np.float32),
    )

###########################
#  process stream flow data
###########################
if n != 24:
    sys.exit()

load_variables = [
    "river_discharge_in_the_last_24_hours",
    "runoff_water_equivalent",
    "snow_depth_water_equivalent",
    "soil_wetness_index",
]

for k in tqdm(range(len(load_variables))):
    data_list = []
    dates_list = []
    for i in tqdm(range(years), leave=False):
        ds1 = xr.load_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/LIS/{load_variables[k]}/{load_variables[k]}_{start_year+i}.grib",
            engine="cfgrib",
        )
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(
                time=slice(f"{start_year+i}-01-01", f"{start_year+i}-12-31")
            )
            data3d = ds1_slice.data
            print(data3d.shape)
            if regional_data:
                data_list.append(
                    np.nan_to_num(data3d[:, 30:286, :576])
                )  # masked_invalid
            else:
                data_list.append(np.nan_to_num(data3d))  # masked_invalid
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    np.save(
        f"{folder_path}/{load_variables[k]}_{n}hr_{start_year}-{start_year+years-1}.npy",
        data_all.astype(np.float32),
    )
