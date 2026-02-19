import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import colormaps as cmaps
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.ticker as mticker
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_prediction(
    input, output, target, lon, lat, dates, diff=False, varname="unknown"
):
    """
    Plots model input, output, and target for one variable on geographical maps.
    """
    steps = output.shape[0]
    assert dates.size == steps, "Dates length must match the number of steps"
    proj = ccrs.PlateCarree()
    extent = [lon[0], lon[-1], lat[-1], lat[0]]
    print(extent)
    cmap = "viridis"
    cmap = cmaps.WhiteBlueGreenYellowRed
    cmap = cmaps.deep
    cmapdiff = cmaps.w_ymiddle1

    for step in range(steps):
        input_np = input[-1]
        _min = np.nanquantile(input_np[np.nonzero(input_np)], 0.05)
        _max = np.nanquantile(input_np[np.nonzero(input_np)], 0.95)
        # _maxdiff = np.max(target[0] -input[-1])
        # _mindiff = np.min(target[0] -input[-1])
        diff_np = target[0] - input[-1]
        diff_np[diff_np == 0] = np.nan
        _maxdiff = np.nanquantile(abs(diff_np), 0.9)
        _mindiff = np.nanquantile(abs(diff_np), 0.1)
        print(
            "[%-.10s] min=%.3e max=%.3e maxdiff=%.3e mindiff=%.3e"
            % (varname, _min, _max, _maxdiff, _mindiff)
        )
        _mindiff = -_maxdiff  # for plot setting

        norm = None
        normdiff = None
        if varname == "river_discharge_in_the_last_24_hours":  # special case
            from matplotlib.colors import LogNorm, SymLogNorm

            norm = LogNorm(vmin=1e-1, vmax=_max)
            normdiff = SymLogNorm(linthresh=0.1, vmin=-_max, vmax=_max)
            _min = None
            _max = None
            _maxdiff = None
            _mindiff = None
        fig, axs = plt.subplots(
            1, 3, figsize=(24, 7), subplot_kw={"projection": ccrs.PlateCarree()}
        )  # Create a new figure for each pair
        fig.suptitle(varname.upper(), fontsize=18)
        imratio = input[-1].shape[0] / input[-1].shape[1]
        # Input
        ax = axs[0]
        ax.add_feature(
            cfeature.LAND, facecolor="#f0e6c8", edgecolor="0.3", linewidth=0.2
        )
        ax.add_feature(cfeature.STATES, linewidth=0.1)
        ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor="steelblue")
        ax.set_extent(extent, crs=proj)
        im = ax.imshow(
            input[-1],
            cmap=cmap,
            vmin=_min,
            vmax=_max,
            extent=extent,
            transform=proj,
            norm=norm,
        )
        ax.set_title(f"Model Input [last element in the sequence]\n", fontsize=16)
        gl = ax.gridlines(
            crs=proj,
            draw_labels=True,
            linewidth=2,
            color="gray",
            alpha=1.0,
            linestyle="--",
        )
        gl.top_labels = False
        gl.left_labels = True
        gl.right_labels = False
        gl.bottom_labels = True
        gl.xlines = False
        gl.ylines = False
        gl.xlocator = mticker.FixedLocator(
            [lon[len(lon) // 10], lon[len(lon) // 2], lon[-(len(lon) // 10 + 1)]]
        )
        gl.ylocator = mticker.FixedLocator(
            [lat[len(lat) // 10], lat[len(lat) // 2], lat[-len(lat) // 10 + 1]]
        )
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation="vertical",
            extend="both",
            fraction=0.047 * imratio,
            pad=0.04,
        )
        cbar.ax.tick_params(labelsize=16)

        # Ground-truth
        ax = axs[1]
        ax.add_feature(cfeature.STATES, linewidth=0.1)
        ax.set_extent(extent, crs=proj)
        if diff:
            im = ax.imshow(
                target[step] - input[-1],
                cmap=cmapdiff,
                vmin=_mindiff,
                vmax=_maxdiff,
                extent=extent,
                transform=proj,
                norm=normdiff,
            )
            ax.set_title(
                f'Ground Truth - Input (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        else:
            im = ax.imshow(
                target[step],
                cmap=cmap,
                vmin=_min,
                vmax=_max,
                extent=extent,
                transform=proj,
                norm=norm,
            )
            ax.set_title(
                f'Ground Truth (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation="vertical",
            extend="both",
            fraction=0.047 * imratio,
            pad=0.04,
        )
        cbar.ax.tick_params(labelsize=16)
        gl = ax.gridlines(
            crs=proj,
            draw_labels=True,
            linewidth=2,
            color="gray",
            alpha=1.0,
            linestyle="--",
        )
        gl.top_labels = False
        gl.left_labels = True
        gl.right_labels = False
        gl.bottom_labels = True
        gl.xlines = False
        gl.ylines = False
        gl.xlocator = mticker.FixedLocator(
            [lon[len(lon) // 10], lon[len(lon) // 2], lon[-(len(lon) // 10 + 1)]]
        )
        gl.ylocator = mticker.FixedLocator(
            [lat[len(lat) // 10], lat[len(lat) // 2], lat[-len(lat) // 10 + 1]]
        )
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER

        # Model prediction
        ax = axs[2]
        ax.add_feature(cfeature.STATES, linewidth=0.1)
        ax.set_extent(extent, crs=proj)
        if diff:
            im = ax.imshow(
                output[step] - input[-1],
                cmap=cmapdiff,
                vmin=_mindiff,
                vmax=_maxdiff,
                extent=extent,
                transform=proj,
                norm=normdiff,
            )
            ax.set_title(
                f'Model Prediction - Input (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        else:
            im = ax.imshow(
                output[step],
                cmap=cmap,
                vmin=_min,
                vmax=_max,
                extent=extent,
                transform=proj,
                norm=norm,
            )
            ax.set_title(
                f'Model Prediction (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation="vertical",
            extend="both",
            fraction=0.047 * imratio,
            pad=0.04,
        )
        cbar.ax.tick_params(labelsize=16)
        gl = ax.gridlines(
            crs=proj,
            draw_labels=True,
            linewidth=2,
            color="gray",
            alpha=1.0,
            linestyle="--",
        )
        gl.top_labels = False
        gl.left_labels = True
        gl.right_labels = False
        gl.bottom_labels = True
        gl.xlines = False
        gl.ylines = False
        gl.xlocator = mticker.FixedLocator(
            [lon[len(lon) // 10], lon[len(lon) // 2], lon[-(len(lon) // 10 + 1)]]
        )
        gl.ylocator = mticker.FixedLocator(
            [lat[len(lat) // 10], lat[len(lat) // 2], lat[-len(lat) // 10 + 1]]
        )
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER

        fig.savefig(f"{varname}_step{step}.png")
        plt.show()
        plt.close()


def load_severity_thresholds(inputdir):
    """
    Load flood severity thresholds from NetCDF files for different return periods.

    Parameters:
    fp_thresholds (str): File path pattern for the threshold files.
    inputdir (str): Directory containing the threshold files.

    Returns:
    xarray.Dataset: Dataset containing return period thresholds with dimensions (return_period, lat, lon
    """
    import xarray as xr

    return_levels = [1.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
    INPUT_FILES = [
        f"{inputdir}/flood_threshold_glofas_v4_rl_{rl:.1f}.nc"
        for rl in return_levels
    ]
    datasets = []
    for rl, file in zip(return_levels, INPUT_FILES):
        ds = xr.open_dataset(file)
        # Get variable name automatically (e.g., 'rl_1.5')
        varname = list(ds.data_vars.keys())[0]
        # Rename to a common name, e.g. 'threshold'
        ds = ds.rename({varname: "threshold"})
        # Add a coordinate for return period
        ds = ds.expand_dims({"return_period": [rl]})
        datasets.append(ds)
    # Concatenate all along 'return_period'
    ds_combined = xr.concat(datasets, dim="return_period")
    return ds_combined


def compute_severity(discharge, ds_thresholds):
    """
    Compute flood severity levels based on discharge and return period thresholds.

    Parameters:
    discharge (xarray.DataArray): 2D array of discharge values with dimensions (lat, lon).
    ds_thresholds (xarray.Dataset): Dataset containing return period thresholds with dimensions (return_period, lat, lon).

    Returns:
    xarray.DataArray: 2D array of severity levels with dimensions (lat, lon).
    """
    # Extract return periods as numpy array
    return_periods = ds_thresholds.return_period.values
    # Compute boolean mask: discharge > thresholds
    mask = discharge > ds_thresholds["threshold"]
    # 3For each location, find the largest return period satisfying the mask
    # Replace False with NaN and take max weighted by return_period
    severity = (mask * return_periods[:, np.newaxis, np.newaxis]).max(
        dim="return_period"
    )
    # fill missing (no exceedance) with 0 or NaN
    severity = severity.fillna(0)
    return severity


def plot_severity_map(severity_list, dates=None, return_levels=None):
    """
    Plot flood severity map using Cartopy.

    Parameters:
    severity (xarray.DataArray): 2D array of severity levels with dimensions (lat, lon).
    """
    if dates is not None:
        dates = np.atleast_1d(dates)
    ndays = len(severity_list)
    fig, axs = plt.subplots(
        1, ndays, figsize=(8 * ndays, 7), subplot_kw={"projection": ccrs.PlateCarree()}, squeeze=False
    )
    for i in range(ndays):
        ax = axs[0, i]
        ax.add_feature(
            cfeature.LAND, facecolor="#f0e6c8", edgecolor="0.3", linewidth=0.2
        )
        ax.add_feature(cfeature.STATES, linewidth=0.1)
        ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor="steelblue")
        if dates is not None:
            ax.set_title(f"IL {dates[i].astype('datetime64[h]')}", fontsize=14)
        severity = severity_list[i]
        # Restrict to dataset extent
        # Use discrete colormap if return_levels are provided
        if return_levels is None:
            # Auto-detect unique levels in the data (ignoring zeros or NaNs)
            return_levels = np.sort(
                np.unique(
                    severity.values[~np.isnan(severity.values) & (severity.values != 0)]
                )
            )
        n_levels = len(return_levels)
        levels = np.arange(n_levels + 1)
        # Define discrete levels (assuming integer categories, e.g., 0–4)
        # Use the YlGnBu colormap (categorical)
        cmap = plt.get_cmap("YlGnBu", n_levels)
        boundaries = np.append(return_levels, return_levels[-1] + 1)
        norm = mcolors.BoundaryNorm(boundaries=boundaries, ncolors=cmap.N)
        # Mask NaN and zero values
        severity_masked = severity.where(~np.isnan(severity) & (severity != 0))
        # Plot the severity map
        im = ax.imshow(
            severity_masked.values,
            extent=[
                float(severity.lon[0]),
                float(severity.lon[-1]),
                float(severity.lat[-1]),
                float(severity.lat[0]),
            ],  # Add this line
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            origin="upper",  # Important for correct orientation
            interpolation="nearest",  # No smoothing between pixels
        )
        # Add colorbar
        cbar = plt.colorbar(
            im,
            ax=ax,
            orientation="vertical",
            pad=0.04,
            fraction=0.047
            * severity_masked.values.shape[0]
            / severity_masked.values.shape[1],
        )
        cbar.ax.tick_params(labelsize=14)
        cbar.set_label("Flood severity (return period, years)")
        if return_levels is not None:
            cbar.set_ticks(return_levels)
        cbar.set_ticklabels([str(r) for r in return_levels])
    plt.show()
