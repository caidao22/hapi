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

folder_path = "./preprocessed_data"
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

# process DEM data
dem_data = np.nan_to_num(pd.read_csv("./dem_data.csv", header=None).to_numpy())
dem_data = np.tile(dem_data[17:273, 39:551], (24 // n * (3 * 365+1), 1, 1)) # 3 years
np.save(f"{folder_path}/dem_{n}hr_2000-2002.npy", dem_data)

data_all = [[] for _ in range(len(load_variables))]
dates_all = []
for k in tqdm(range(len(load_variables))):
    for i in tqdm(range(3), leave=False):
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
                data_all[k].append(
                        np.nan_to_num(data3d[:, 17:273, 39:551])
                )  # masked_invalid
            else:
                data_all[k].append(np.nan_to_num(data3d))  # masked_invalid

            ## full_data[k].append(np.ma.masked_invalid(ds1[var].data[1:]))
            if save_extra_info:
                if ds1_slice.step.ndim != 0:
                    dates_one_year = [
                        x + y
                        for x in ds1_slice.time.values
                        for y in ds1_slice.step.values[::n] - ds1_slice.step.values[0]
                    ]
                else:
                    dates_one_year = ds1_slice.time.values[::n]
                dates_all.append(dates_one_year)
    if save_extra_info:
        save_extra_info = False
        if regional_data:
            lat = ds1_slice.latitude.values[17:273]
            lon = ds1_slice.longitude.values[39:551]
        else:
            lat = ds1_slice.latitude.values
            lon = ds1_slice.longitude.values
        date = np.concatenate(dates_all)
    dshape = data_all[k][-1].shape
    data_all[k] = np.concatenate(data_all[k]).reshape(-1, dshape[-2], dshape[-1])
    np.save(
        f"{folder_path}/{load_variables[k]}_{n}hr_2000-2002.npy", data_all[k]
    )
    if dates_all:
        np.save(f"{folder_path}/date_{n}hr_2000-2002.npy", date)
        np.save(f"{folder_path}/lat_{n}hr_2000-2002.npy", lat)
        np.save(f"{folder_path}/lon_{n}hr_2000-2002.npy", lon)
# data_all = np.stack(data_all, axis=1)
# np.savez('data_2000-2002.npz',data=data_all)
