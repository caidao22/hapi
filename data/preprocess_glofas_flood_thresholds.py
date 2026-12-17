import argparse
import os
from pathlib import Path

import numpy as np
import xarray as xr
import xesmf as xe


RETURN_LEVELS = [1.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
INPUT_FILES = [f"flood_threshold_glofas_v4_rl_{rl:.1f}.nc" for rl in RETURN_LEVELS]
DEFAULT_LON_MIN = -124.925
DEFAULT_LON_MAX = -67.375
DEFAULT_LAT_MAX = 49.975
DEFAULT_LAT_MIN = 24.425


def _load_target_grid(metadata_dir: Path, step_interval_tag: str, date_range: str):
    lat = np.load(metadata_dir / f"lat_{step_interval_tag}_{date_range}.npy")
    lon = np.load(metadata_dir / f"lon_{step_interval_tag}_{date_range}.npy")
    return lat, lon


def _select_exact_grid(ds: xr.Dataset, lat: np.ndarray, lon: np.ndarray) -> xr.Dataset:
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    return ds.sel(
        {lat_name: xr.DataArray(lat, dims=(lat_name,)), lon_name: xr.DataArray(lon, dims=(lon_name,))},
        method="nearest",
    )


def _crop_by_bounds(ds: xr.Dataset, lat_min, lat_max, lon_min, lon_max) -> xr.Dataset:
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    eps = 1e-6
    lat_values = ds[lat_name].values
    lat_slice = slice(lat_max + eps, lat_min - eps) if lat_values[0] > lat_values[-1] else slice(lat_min - eps, lat_max + eps)
    lon_slice = slice(lon_min - eps, lon_max + eps)
    return ds.sel({lat_name: lat_slice, lon_name: lon_slice})


def _regrid_to_latlon(ds: xr.Dataset, lat: np.ndarray, lon: np.ndarray, method: str):
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    target_grid = xr.Dataset(
        {
            lon_name: ([lon_name], lon),
            lat_name: ([lat_name], lat),
        }
    )
    regridder = xe.Regridder(ds, target_grid, method=method, reuse_weights=False)
    try:
        return regridder(ds)
    finally:
        regridder.clean_weight_file()


def process_threshold_file(
    input_path: Path,
    output_path: Path,
    mode: str,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    crop_bounds: tuple[float, float, float, float] | None = None,
    regrid_method: str = "bilinear",
):
    print(f"➡️ Processing {input_path.name}")
    ds = xr.open_dataset(input_path)
    try:
        if mode == "exact":
            ds_out = _select_exact_grid(ds, lat, lon)
        elif mode == "regrid":
            ds_out = _regrid_to_latlon(ds, lat, lon, regrid_method)
            if crop_bounds is not None:
                ds_out = _crop_by_bounds(ds_out, *crop_bounds)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        ds_out.to_netcdf(output_path)
    finally:
        ds.close()
    print(f"   ✅ Saved cropped file to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare GloFAS flood thresholds by exact grid selection or regridding.")
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    # Both default to $HAPI_DATA_ROOT/conus_5km when the variable is set.
    data_root = os.environ.get("HAPI_DATA_ROOT")
    default_dir = Path(data_root) / "conus_5km" if data_root else None
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_dir,
        required=default_dir is None,
        help="Output directory (default: $HAPI_DATA_ROOT/conus_5km)",
    )
    parser.add_argument("--mode", choices=["exact", "regrid"], default="exact")
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=default_dir,
        required=default_dir is None,
        help="Directory holding lat/lon grid .npy files (default: $HAPI_DATA_ROOT/conus_5km)",
    )
    parser.add_argument("--step-interval-tag", default="24hr")
    parser.add_argument("--date-range", default="2005-2024")
    parser.add_argument("--regrid-method", default="bilinear")
    parser.add_argument("--lat-min", type=float, default=DEFAULT_LAT_MIN)
    parser.add_argument("--lat-max", type=float, default=DEFAULT_LAT_MAX)
    parser.add_argument("--lon-min", type=float, default=DEFAULT_LON_MIN)
    parser.add_argument("--lon-max", type=float, default=DEFAULT_LON_MAX)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lat, lon = _load_target_grid(args.metadata_dir, args.step_interval_tag, args.date_range)
    print(
        f"Target grid: lat {lat[0]} -> {lat[-1]} ({len(lat)}), lon {lon[0]} -> {lon[-1]} ({len(lon)})"
    )
    crop_bounds = (args.lat_min, args.lat_max, args.lon_min, args.lon_max)

    for fname in INPUT_FILES:
        input_path = args.input_dir / fname
        output_path = args.output_dir / fname
        if not input_path.exists():
            print(f"⚠️ Skipping missing file: {input_path}")
            continue
        process_threshold_file(
            input_path,
            output_path,
            mode=args.mode,
            lat=lat,
            lon=lon,
            crop_bounds=crop_bounds,
            regrid_method=args.regrid_method,
        )


if __name__ == "__main__":
    main()
