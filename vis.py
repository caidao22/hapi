"""Visualization functions for flood forecasting model evaluation.

Provides geographic map plots (prediction vs ground truth), hydrograph time series
at gauge stations, and flood severity maps based on GloFAS return-period thresholds.
"""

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
    input, output, target, lon, lat, dates, diff=False, varname="unknown",
    savepath=None, mask=None,
):
    """Plot model input, output, and target for one variable on geographical maps.

    Creates a 3-panel figure per lead-time step:
      (a) Model input (last time step in the input sequence)
      (b) Ground truth (or ground truth minus input if diff=True)
      (c) Model prediction (or prediction minus input if diff=True)

    Color scale is set from the 5th–95th percentile of nonzero input values.
    River discharge uses log-scale normalization (LogNorm / SymLogNorm).

    Parameters:
        input:   (T_history, H, W) input field array
        output:  (steps, H, W) model prediction array
        target:  (steps, H, W) ground truth array
        lon:     longitude array or (lon_min, lon_max) tuple
        lat:     latitude array or (lat_min, lat_max) tuple
        dates:   (steps,) datetime64 array, one per lead-time step
        diff:    if True, plot difference from input instead of raw fields
        varname: variable name used for title and default filename
        savepath: output file path; defaults to '{varname}_step{step}.png'
        mask:    (H, W) boolean array; True = valid pixel, False = padding.
                 Masked pixels become transparent so the white background shows.
    """
    steps = output.shape[0]
    assert dates.size == steps, "Dates length must match the number of steps"
    proj = ccrs.PlateCarree()
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    extent = [float(np.nanmin(lon)), float(np.nanmax(lon)),
              float(np.nanmin(lat)), float(np.nanmax(lat))]
    # A two-value latitude input is a geographic bounds tuple, not a row-order
    # vector. The model arrays are stored north-to-south, matching ERA5/GloFAS
    # latitude order, so their first row should be drawn at the northern edge.
    x_ticks = [float(x) for x in np.linspace(extent[0], extent[1], 3)]
    y_ticks = [float(y) for y in np.linspace(extent[2], extent[3], 3)]
    lon_formatter = mticker.FuncFormatter(
        lambda x, pos: f"{abs(float(x)):g}{'E' if x > 0 else 'W' if x < 0 else ''}"
    )
    lat_formatter = mticker.FuncFormatter(
        lambda y, pos: f"{abs(float(y)):g}{'N' if y > 0 else 'S' if y < 0 else ''}"
    )
    cmap = "viridis"
    cmap = cmaps.WhiteBlueGreenYellowRed
    cmap = cmaps.deep
    cmapdiff = cmaps.w_ymiddle1

    def _apply_mask(data):
        """Mask padding pixels so they render as transparent."""
        if mask is not None:
            return np.ma.masked_where(~mask, data)
        return data

    for step in range(steps):
        # Compute color scale from nonzero values in the input
        input_np = input[-1]
        _min = np.nanquantile(input_np[np.nonzero(input_np)], 0.05)
        _max = np.nanquantile(input_np[np.nonzero(input_np)], 0.95)
        # Compute symmetric difference scale for diff plots
        diff_np = target[0] - input[-1]
        diff_np[diff_np == 0] = np.nan
        _maxdiff = np.nanquantile(abs(diff_np), 0.9)
        _mindiff = np.nanquantile(abs(diff_np), 0.1)
        print(
            "[%-.10s] min=%.3e max=%.3e maxdiff=%.3e mindiff=%.3e"
            % (varname, _min, _max, _maxdiff, _mindiff)
        )
        _mindiff = -_maxdiff  # symmetric range for diverging colormap

        # River discharge spans many orders of magnitude — use log scale
        norm = None
        normdiff = None
        if varname == "river_discharge_in_the_last_24_hours":
            from matplotlib.colors import LogNorm, SymLogNorm

            norm = LogNorm(vmin=1e-1, vmax=_max)
            normdiff = SymLogNorm(linthresh=0.1, vmin=-_max, vmax=_max)
            _min = None
            _max = None
            _maxdiff = None
            _mindiff = None

        # One figure per lead-time step with 3 panels
        fig, axs = plt.subplots(
            1, 3, figsize=(24, 7), subplot_kw={"projection": ccrs.PlateCarree()}
        )
        fig.suptitle(varname.upper(), fontsize=18)
        imratio = input[-1].shape[0] / input[-1].shape[1]
        panel_labels = ['(a)', '(b)', '(c)']

        # --- Panel (a): Model input (last element in the history sequence) ---
        ax = axs[0]
        # ax.set_extent(extent, crs=proj)
        im = ax.imshow(
            _apply_mask(input[-1]),
            cmap=cmap,
            vmin=_min,
            vmax=_max,
            extent=extent,
            transform=proj,
            norm=norm,
            zorder=1,
        )
        ax.add_feature(cfeature.LAND, facecolor="white", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="0.2", zorder=2)
        ax.add_feature(cfeature.STATES, linewidth=0.2, edgecolor="0.4", zorder=3)
        ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor="steelblue", zorder=4)
        ax.set_title(f"Model Input [last element in the sequence]\n", fontsize=16)
        ax.text(0.02, 0.98, panel_labels[0], transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))
        # Coordinate grid labels (lon/lat) at ~10%, 50%, 90% of the extent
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
        gl.xlocator = mticker.FixedLocator(x_ticks)
        gl.ylocator = mticker.FixedLocator(y_ticks)
        gl.xformatter = lon_formatter
        gl.yformatter = lat_formatter
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation="vertical",
            extend="both",
            fraction=0.047 * imratio,
            pad=0.04,
        )
        cbar.ax.tick_params(labelsize=16)

        # --- Panel (b): Ground truth ---
        # In diff mode, shows (target - input) to highlight the change
        ax = axs[1]
        if diff:
            im = ax.imshow(
                _apply_mask(target[step] - input[-1]),
                cmap=cmapdiff,
                vmin=_mindiff,
                vmax=_maxdiff,
                extent=extent,
                transform=proj,
                norm=normdiff,
                zorder=1,
            )
            ax.set_title(
                f'Ground Truth - Input (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        else:
            im = ax.imshow(
                _apply_mask(target[step]),
                cmap=cmap,
                vmin=_min,
                vmax=_max,
                extent=extent,
                transform=proj,
                norm=norm,
                zorder=1,
            )
            ax.set_title(
                f'Ground Truth (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        ax.add_feature(cfeature.LAND, facecolor="white", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="0.2", zorder=2)
        ax.add_feature(cfeature.STATES, linewidth=0.2, edgecolor="0.4", zorder=3)
        ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor="steelblue", zorder=4)
        ax.text(0.02, 0.98, panel_labels[1], transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))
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
        gl.xlocator = mticker.FixedLocator(x_ticks)
        gl.ylocator = mticker.FixedLocator(y_ticks)
        gl.xformatter = lon_formatter
        gl.yformatter = lat_formatter

        # --- Panel (c): Model prediction ---
        # In diff mode, shows (prediction - input) to highlight the predicted change
        ax = axs[2]
        if diff:
            im = ax.imshow(
                _apply_mask(output[step] - input[-1]),
                cmap=cmapdiff,
                vmin=_mindiff,
                vmax=_maxdiff,
                extent=extent,
                transform=proj,
                norm=normdiff,
                zorder=1,
            )
            ax.set_title(
                f'Model Prediction - Input (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        else:
            im = ax.imshow(
                _apply_mask(output[step]),
                cmap=cmap,
                vmin=_min,
                vmax=_max,
                extent=extent,
                transform=proj,
                norm=norm,
                zorder=1,
            )
            ax.set_title(
                f'Model Prediction (Lead Time = {24*(step+1)} hrs)\n {dates[step].astype("datetime64[h]")}',
                fontsize=16,
            )
        ax.add_feature(cfeature.LAND, facecolor="white", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="0.2", zorder=2)
        ax.add_feature(cfeature.STATES, linewidth=0.2, edgecolor="0.4", zorder=3)
        ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor="steelblue", zorder=4)
        ax.text(0.02, 0.98, panel_labels[2], transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))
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
        gl.xlocator = mticker.FixedLocator(x_ticks)
        gl.ylocator = mticker.FixedLocator(y_ticks)
        gl.xformatter = lon_formatter
        gl.yformatter = lat_formatter

        # Save figure (defaults to '{varname}_step{step}.png' if savepath not given)
        outpath = savepath or f"{varname}_step{step}.png"
        dpi = 600 if outpath.endswith('.png') else 300
        fig.savefig(outpath, dpi=dpi, bbox_inches='tight')
        plt.show()
        plt.close()


def load_severity_thresholds(inputdir):
    """Load GloFAS v4 flood severity thresholds for multiple return periods.

    Reads one NetCDF file per return period (1.5, 2, 5, ..., 500 years),
    renames the data variable to 'threshold', and concatenates them along
    a new 'return_period' dimension.

    Parameters:
        inputdir: directory containing 'flood_threshold_glofas_v4_rl_*.nc' files

    Returns:
        xarray.Dataset with dimensions (return_period, lat, lon)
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
        varname = list(ds.data_vars.keys())[0]
        ds = ds.rename({varname: "threshold"})
        ds = ds.expand_dims({"return_period": [rl]})
        datasets.append(ds)
    ds_combined = xr.concat(datasets, dim="return_period")
    return ds_combined


def compute_severity(discharge, ds_thresholds):
    """Compute flood severity as the largest exceeded return period at each grid cell.

    For each (lat, lon) location, finds the highest return-period threshold
    that the discharge exceeds. Locations with no exceedance get severity 0.

    Parameters:
        discharge:     (H, W) array of discharge values (physical units, m3/s)
        ds_thresholds: xarray.Dataset with 'threshold' variable,
                       dimensions (return_period, lat, lon)

    Returns:
        xarray.DataArray of severity levels (return period values), shape (lat, lon)
    """
    return_periods = ds_thresholds.return_period.values
    # Boolean mask: True where discharge exceeds each return-period threshold
    mask = discharge > ds_thresholds["threshold"]
    # Multiply mask by return periods and take max — gives the largest exceeded level
    severity = (mask * return_periods[:, np.newaxis, np.newaxis]).max(
        dim="return_period"
    )
    severity = severity.fillna(0)
    return severity


def plot_hydrographs(pred_ts, target_ts, dates, station_ids, savepath=None):
    """Plot hydrograph panels comparing predicted vs observed discharge at gauge stations.

    Creates an N x 4 grid of panels. Each panel shows a daily time series of
    predicted and observed river discharge, with NSE and KGE metrics annotated.
    Only the bottom row shows date tick labels to reduce clutter.

    Parameters:
        pred_ts:     (nstations, T) array of predicted discharge (m3/s)
        target_ts:   (nstations, T) array of observed discharge (m3/s)
        dates:       (T,) datetime64 array of dates
        station_ids: (nstations,) array of station ID strings
        savepath:    output file path (supports .pdf, .png, .eps); None = no save
    """
    import matplotlib.dates as mdates
    import string

    nstations = pred_ts.shape[0]
    nrows = (nstations + 3) // 4  # ceil division for 4-column layout
    ncols = min(nstations, 4)
    dates_plot = np.asarray(dates, dtype="datetime64[D]").astype("O")
    panel_labels = list(string.ascii_lowercase)

    def _nse(pred, obs):
        """Nash-Sutcliffe Efficiency: 1 = perfect, <0 = worse than mean."""
        denom = np.sum((obs - np.mean(obs))**2)
        if denom == 0:
            return np.nan
        return 1 - np.sum((pred - obs)**2) / denom

    def _kge(pred, obs):
        """Kling-Gupta Efficiency: 1 = perfect, accounts for correlation, bias, variability."""
        if np.std(obs) == 0 or np.mean(obs) == 0:
            return np.nan
        r = np.corrcoef(pred, obs)[0, 1]
        alpha = np.std(pred) / np.std(obs)
        beta = np.mean(pred) / np.mean(obs)
        return 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

    fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axs = np.atleast_2d(axs)
    for j in range(nstations):
        r, c = divmod(j, ncols)
        ax = axs[r, c]
        nse = _nse(pred_ts[j], target_ts[j])
        kge = _kge(pred_ts[j], target_ts[j])
        ax.plot(dates_plot, target_ts[j], color='tab:blue', linewidth=2.2, label='Observed')
        ax.plot(dates_plot, pred_ts[j], color='tab:red', linewidth=1.8,
                linestyle='--', alpha=0.85, label='Predicted')
        ax.set_ylim(bottom=0)  # discharge is non-negative
        # Panel label (a), (b), ... in top-left corner
        ax.text(0.02, 0.95, f"({panel_labels[j]})", transform=ax.transAxes,
                fontsize=11, fontweight='bold', va='top')
        ax.set_title(f"Station {station_ids[j]}", fontsize=11)
        # Metrics in a text box in top-right corner
        ax.text(0.97, 0.95, f"NSE={nse:.2f}\nKGE={kge:.2f}",
                transform=ax.transAxes, fontsize=9, va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor='0.7', alpha=0.85))
        ax.tick_params(axis='y', labelsize=10)
        # Only show x-axis date labels on the bottom row to reduce clutter
        if r < nrows - 1:
            ax.tick_params(axis='x', labelbottom=False, labelsize=10)
        else:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.tick_params(axis='x', rotation=30, labelsize=10)
        if c == 0:
            ax.set_ylabel(r'Discharge [m$^3$ s$^{-1}$]', fontsize=11)
        # Legend only in first panel to avoid repetition
        if j == 0:
            ax.legend(fontsize=10, loc='upper left', bbox_to_anchor=(0.12, 1.0),
                      framealpha=0.85)
    # Hide unused axes when nstations is not a multiple of 4
    for j in range(nstations, nrows * ncols):
        r, c = divmod(j, ncols)
        axs[r, c].set_visible(False)
    fig.tight_layout()
    if savepath:
        dpi = 600 if savepath.endswith('.png') else 300
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_severity_map(severity_list, dates=None, return_levels=None, titles=None,
                      savepath=None):
    """Plot flood severity maps on geographic projections.

    Each panel shows which return-period threshold is exceeded at each grid cell,
    using a discrete YlGnBu colormap. One panel per lead-time step.

    Parameters:
        severity_list: list of xarray.DataArray, each (lat, lon) with severity values
        dates:         datetime64 array for panel titles; supports scalar, 1D, or 2D.
                       Ignored when ``titles`` is provided.
        return_levels: explicit return-period levels for the colorbar;
                       if None, auto-detected from the data
        titles:        list of str, one per panel. Overrides date-based titles.
        savepath:      output file path; None = no save
    """
    if dates is not None:
        dates = np.asarray(dates)
    ndays = len(severity_list)
    fig, axs = plt.subplots(
        1, ndays, figsize=(8 * ndays, 7), subplot_kw={"projection": ccrs.PlateCarree()}, squeeze=False
    )
    import string
    panel_labels = list(string.ascii_lowercase)
    if return_levels is None:
        detected_levels = []
        for severity in severity_list:
            values = severity.values
            detected_levels.extend(values[~np.isnan(values) & (values != 0)].ravel().tolist())
        return_levels = np.array(sorted(set(detected_levels)))
    else:
        return_levels = np.asarray(return_levels)

    base_cmap = plt.cm.GnBu
    cmap = mcolors.ListedColormap(
        [base_cmap(x) for x in np.linspace(0.15, 0.95, len(return_levels))]
    )
    cmap.set_bad("#f7f7f7")
    boundaries = np.concatenate(([0], return_levels))
    norm = mcolors.BoundaryNorm(boundaries=boundaries, ncolors=cmap.N)

    for i in range(ndays):
        ax = axs[0, i]
        severity = severity_list[i]
        # Mask zero/NaN pixels (no exceedance) so background shows through
        severity_masked = severity.where(~np.isnan(severity) & (severity != 0))
        sev_extent = [
            float(severity.lon[0]),
            float(severity.lon[-1]),
            float(severity.lat[-1]),
            float(severity.lat[0]),
        ]
        ax.set_facecolor("#f7f7f7")
        im = ax.imshow(
            severity_masked.values,
            extent=sev_extent,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            origin="upper",
            interpolation="nearest",
            alpha=0.9,
            zorder=1,
        )
        # Draw geographic features on top of the raster so they remain visible
        ax.add_feature(cfeature.LAND, facecolor="#f7f7f7", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#eef5fb", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#333333", zorder=2)
        ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#555555", zorder=2)
        ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor="#444444", zorder=3)
        ax.add_feature(cfeature.RIVERS, linewidth=0.4, edgecolor="#4a90d9", alpha=0.6, zorder=4)
        ax.set_extent(sev_extent, crs=ccrs.PlateCarree())
        # Panel title: use explicit titles if provided, otherwise fall back to dates
        if titles is not None and i < len(titles):
            ax.set_title(titles[i], fontsize=14)
        elif dates is not None:
            if dates.ndim > 1:
                idate = dates[0, i]
            elif dates.ndim == 1:
                idate = dates[i]
            else:
                idate = dates
            ax.set_title(f"{idate.astype('datetime64[h]')}", fontsize=14)
        ax.text(0.02, 0.98, f"({panel_labels[i]})", transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))
        cbar = plt.colorbar(
            im,
            ax=ax,
            orientation="vertical",
            pad=0.02,
            fraction=0.05,
        )
        cbar.set_label("Return period exceeded (years)")
        cbar.set_ticks(return_levels)
        cbar.set_ticklabels([str(r) for r in return_levels])
    if savepath:
        dpi = 600 if savepath.endswith('.png') else 300
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight')
    plt.show()
