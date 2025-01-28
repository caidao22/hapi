import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import pygrib
import imageio
from tqdm import tqdm
import cartopy.crs as ccrs
import cartopy
import os
import pandas as pd

save_extra_info = True
regional_data = True  # George are: 64:128, 320:384

# folder_path = "./preprocessed_data"
folder_path = "/lcrc/project/generative_hydrology/hongzh"
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

load_variables = [
    "runoff",
    "total_precipitation",
    "total_evaporation",
    "volumetric_soil_water_layer_1",
    "surface_solar_radiation_downwards",
]

n = 2  # step size in the data
years = 20  # range of the data

# process DEM data
dem_data = np.nan_to_num(pd.read_csv("./dem_data.csv", header=None).to_numpy())
dem_data = np.tile(
    dem_data[17:273, 39:551], (24 // n * (years * 365 + 1 + (years - 1) // 4), 1, 1)
)  # leap year has 366 days, 2000 is the first leap year in the selected time interval
np.save(f"{folder_path}/dem_{n}hr_2000-{2000+years-1}.npy", dem_data.astype(np.float32))

for k in tqdm(range(len(load_variables))):
    data_list = []
    dates_list = []
    for i in tqdm(range(years), leave=False):
        ds1 = xr.load_dataset(
            f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{load_variables[k]}/{load_variables[k]}_{2000+i}.grib",
            engine="cfgrib",
        )
        # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(time=slice(f"{2000+i}-01-01", f"{2000+i}-12-31"))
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
            if np.nanmin(data3d) < 0:
                print(f"Clipping negative values for {load_variables[k]} year {2000+i}")
                data3d = data3d.clip(0)
            print(data3d.shape)
            if regional_data:
                data_list.append(
                    np.nan_to_num(data3d[:, 17:273, 39:551])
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
            lat = ds1_slice.latitude.values[17:273]
            lon = ds1_slice.longitude.values[39:551]
        else:
            lat = ds1_slice.latitude.values
            lon = ds1_slice.longitude.values
        date = np.concatenate(dates_list)
    dshape = data_list[-1].shape
    data_all = np.concatenate(data_list).reshape(-1, dshape[-2], dshape[-1])
    if dates_list:
        np.save(
            f"{folder_path}/date_{n}hr_2000-{2000+years-1}.npy", date
        )
        np.save(
            f"{folder_path}/lat_{n}hr_2000-{2000+years-1}.npy", lat.astype(np.float32)
        )
        np.save(
            f"{folder_path}/lon_{n}hr_2000-{2000+years-1}.npy", lon.astype(np.float32)
        )
    np.save(
        f"{folder_path}/{load_variables[k]}_{n}hr_2000-{2000+years-1}.npy",
        data_all.astype(np.float32),
    )
