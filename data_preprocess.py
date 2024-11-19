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

folder_path = "./preprocessed_data"
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

# process DEM data
dem_data = pd.read_csv("./dem_data.csv", header=None).to_numpy()
dem_data = np.tile(dem_data[64:128, 320:384], (4384, 1, 1))
np.savez(f"{folder_path}/dem_2000-2002.npz", data=dem_data)

load_variables = [
    "runoff",
    "total_precipitation",
    "total_evaporation",
    "volumetric_soil_water_layer_1",
    "surface_solar_radiation_downwards",
]

part_data = [[] for _ in range(len(load_variables))]
# full_data = [ [] for _ in range(len(load_variables)) ]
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
            data3d = ds1_slice.data.reshape(
                -1, ds1_slice.data.shape[-2], ds1_slice.data.shape[-1]
            )  # flatten time and (possible) step dimensions
            part_data[k].append(
                np.nan_to_num(data3d[:, 64:128, 320:384])
            )  # masked_invalid
            # full_data[k].append(np.ma.masked_invalid(ds1[var].data[1:]))

            if save_extra_info:
                if ds1_slice.coords.get("step") is not None:
                    dates_one_year = [
                        x + y
                        for x in ds1_slice.time.values
                        for y in ds1_slice.step.values
                    ]
                else:
                    dates_one_year = ds1_slice.time.values
                dates_all.append(dates_one_year)
    if save_extra_info:
        save_extra_info = False
        lat = ds1_slice.latitude.values[64:128]
        lon = ds1_slice.longitude.values[320:384]
        date = np.concatenate(dates_all)
    part_data[k] = np.concatenate(part_data[k]).reshape(-1, 64, 64)
    np.savez(f"{folder_path}/{load_variables[k]}_2000-2002.npz", data=part_data[k])
    print(part_data[k].shape)
    if dates_all:
        np.savez(
            f"{folder_path}/date_lat_lon_2000-2002.npz", date=date, lat=lat, lon=lon
        )
# part_data = np.stack(part_data, axis=1)
# np.savez('data_2000-2002.npz',data=part_data)
