import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import pygrib
import imageio
from tqdm import tqdm
import cartopy.crs as ccrs
import cartopy

load_variables = ["runoff", "surface_latent_heat_flux", "surface_pressure", "surface_sensible_heat_flux", "surface_solar_radiation_downwards"]

part_data = [ [] for _ in range(len(load_variables)) ]
# full_data = [ [] for _ in range(len(load_variables)) ]
for k in tqdm(range(len(load_variables))):
    for i in tqdm(range(3), leave=False):
        ds1 = xr.load_dataset(f"/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{load_variables[k]}/{load_variables[k]}_{2000+i}.grib", engine="cfgrib")
        # ds2 = pygrib.open(f'/lcrc/project/generative_hydrology/flood_model/data/COPERNICUS_DATA/{load_variables[k]}/{load_variables[k]}_{2000+i}.grib') # this ignored the last day of 1999. Message 2 corresponds to the first hour of year 2000.
        for var in ds1.data_vars:
            # full_data[k].append(np.ma.masked_invalid(ds1[var].data[1:]))
            part_data[k].append(np.nan_to_num(ds1[var].data[1:,:,64:128,320:384])) # masked_invalid
    part_data[k] = np.concatenate(part_data[k]).reshape(-1,64,64)
    print(part_data[k].shape)
part_data = np.stack(part_data, axis=1)

np.savez('data_2000-2002.npz',data=part_data)

# full_data = np.array(full_data)
# full_data = full_data.reshape(-1,full_data.shape[-2],full_data.shape[-1])
# plt.imshow(full_data[0,-50:,320:420], origin='lower')
# plt.savefig('test.png')
# plt.close()
# plt.imshow(full_data[0], origin='lower')
# plt.savefig('grib_test.png')
# plt.close()

# cmap = plt.cm.viridis
# cmap.set_bad(color='white')
# base = 0
# pred_steps = 366
# output_path = "Hydrology_vis.gif"
# fps = 20
# writer = imageio.get_writer(output_path, fps=fps)
# bar_shrink = 0.8
# for i in tqdm(range(pred_steps)):
#     fig = plt.figure(figsize=(12, 3))
#     fig.suptitle('Runoff -- Days: '+str(i+1) , fontsize=14, y=0.95)

#     plt.imshow(full_data[i,70:120,325:425], origin='lower', cmap=cmap, vmin = np.min(full_data[i,-50:,320:420]), vmax=np.max(full_data[:,-50:,320:420]))#np.max(full_data))
#     plt.axis('off')
#     plt.colorbar(shrink=bar_shrink)


#     plt.savefig("temp_hydro.png",dpi=300)
#     plt.close()
#     writer.append_data(imageio.imread("temp_hydro.png"))
# writer.close()








    

