import xarray as xr
import xesmf as xe
import numpy as np
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

# Input and output directories
DATA_DIR = Path("./")
OUT_DIR = Path("/lcrc/project/generative_hydrology/hongzh/5km")
# OUT_DIR.mkdir(exist_ok=True)


return_levels = [1.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
INPUT_FILES = [f"flood_threshold_glofas_v4_rl_{rl:.1f}.nc" for rl in return_levels]
# ERA5-land grid
# lon_start, lon_end = -125.0, -67.5
# lat_start, lat_end = 50.0, 24.5
# GoFLAS grid
lon_start, lon_end = -124.925, -67.375
lat_start, lat_end = 52.975, 27.425
eps = 1e-5  # small value to include the boundary points
# Bounding box for cropping (US + nearby regions)
LON_SLICE = slice(lon_start - eps, lon_end + eps)
LAT_SLICE = slice(lat_start + eps, lat_end - eps)

def regrid_and_crop(input_path: Path, output_path: Path, regridder=None):
    # Target global 0.1° grid
    lon_new = np.arange(-180, 180, 0.1)
    lat_new = np.arange(90, -60, -0.1)  # north → south
    target_grid = xr.Dataset(
        {
            "lon": (["lon"], lon_new),
            "lat": (["lat"], lat_new),
        }
    )

    print(f"➡️ Processing {input_path.name}")
    # Open dataset
    ds = xr.open_dataset(input_path)
    # Create regridder if not provided
    if regridder is None:
        print("   Creating regridder...")
        regridder = xe.Regridder(ds, target_grid, method="bilinear", reuse_weights=False)
    # Apply regridding
    ds_regrid = regridder(ds)
    # Crop to region
    ds_crop = ds_regrid.sel(lon=LON_SLICE, lat=LAT_SLICE)
    # Save output
    ds_crop.to_netcdf(output_path)
    print(f"   ✅ Saved regridded file to {output_path.name}")
    return regridder

def crop(input_path: Path, output_path: Path):
    print(f"➡️ Processing {input_path.name}")
    # Open dataset
    ds = xr.open_dataset(input_path)
    # Crop to region
    ds_crop = ds.sel(lon=LON_SLICE, lat=LAT_SLICE)
    # Save output
    ds_crop.to_netcdf(output_path)

if __name__ == "__main__":

    regridder = None  # reuse same weights for consistency

    for fname in INPUT_FILES:
        in_path = DATA_DIR / fname
        out_path = OUT_DIR / fname

        if not in_path.exists():
            print(f"⚠️ Skipping missing file: {in_path}")
            continue

        # regridder = regrid_and_crop(in_path, out_path, regridder=regridder)
        crop(in_path, out_path)
