import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import pygrib
import imageio
from tqdm import tqdm
import cartopy.crs as ccrs
import cartopy
import os

folder_path = "./preprocessed_data"
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

load_variables = ["runoff", "total_precipitation", "total_evaporation", "volumetric_soil_water_layer_1", "surface_solar_radiation_downwards"]

part_data = [ [] for _ in range(len(load_variables)) ]
# full_data = [ [] for _ in range(len(load_variables)) ]
for k in tqdm(range(len(load_variables))):
    for i in tqdm(range(3), leave=False):
        ds1 = xr.load_dataset(f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{load_variables[k]}/{load_variables[k]}_{2000+i}.grib", engine="cfgrib")
        # The data files for some variables contain data for the last day of 1999. Some data files do not have the step dimension and instead flatten this dimension with the time dimension. Thus we select data based on a date range.
        for var in ds1.data_vars:
            ds1_slice = ds1[var].sel(time=slice(f'{2000+i}-01-01', f'{2000+i}-12-31'))
            data3d = ds1_slice.data.reshape(-1, ds1_slice.data.shape[-2], ds1_slice.data.shape[-1]) # flatten time and (possible) step dimensions
            # full_data[k].append(np.ma.masked_invalid(ds1[var].data[1:]))
            part_data[k].append(np.nan_to_num(data3d[:,64:128,320:384])) # masked_invalid
    part_data[k] = np.concatenate(part_data[k]).reshape(-1,64,64)
    np.savez(f'{folder_path}/{load_variables[k]}_2000-2002.npz',data=part_data[k])
    print(part_data[k].shape)

# part_data = np.stack(part_data, axis=1)
# np.savez('data_2000-2002.npz',data=part_data)









    

