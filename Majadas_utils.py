#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  5 15:03:34 2025
"""


import os
import numpy as np
import sys
import pandas as pd
from emagpy import Problem # import the main Problem class from emagpy
from matplotlib import pyplot as plt
from pathlib import Path
import rioxarray as rxr
import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from shapely.geometry import Polygon, MultiPolygon
from datetime import datetime, timedelta
import random
import xarray as xr
from scipy.interpolate import griddata

from affine import Affine


# def load_plot_shapefiles():


def bin_points_to_grid(df, col='HCP0.20', resolution=10, crs="EPSG:25830"):
    # Extract x, y, and value
    x = df['x'].values
    y = df['y'].values
    z = df[col].values

    # Define grid bounds
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    # Compute number of pixels
    ncols = int(np.ceil((xmax - xmin) / resolution))
    nrows = int(np.ceil((ymax - ymin) / resolution))

    # Define bin edges
    xedges = np.linspace(xmin, xmax, ncols + 1)
    yedges = np.linspace(ymin, ymax, nrows + 1)

    # Digitize to get grid indices
    xidx = np.digitize(x, xedges) - 1
    yidx = np.digitize(y, yedges) - 1

    # Create empty grid and count grid for averaging
    grid = np.full((nrows, ncols), np.nan)
    counts = np.zeros((nrows, ncols), dtype=int)

    for xi, yi, val in zip(xidx, yidx, z):
        if 0 <= xi < ncols and 0 <= yi < nrows:
            if np.isnan(grid[yi, xi]):
                grid[yi, xi] = val
            else:
                grid[yi, xi] += val
            counts[yi, xi] += 1

    # Average
    with np.errstate(invalid='ignore'):
        grid = grid / counts
        grid[counts == 0] = np.nan

    # Build xarray DataArray with geo info
    transform = Affine.translation(xedges[0], yedges[0]) * Affine.scale(resolution, resolution)

    x_coords = xedges[:-1] + resolution / 2
    y_coords = yedges[:-1] + resolution / 2

    da = xr.DataArray(
        grid,
        dims=("y", "x"),
        coords={"x": x_coords, "y": y_coords},
        name=col
    )

    da = da.rio.write_crs(crs)
    da.rio.write_transform(transform, inplace=True)
    return da
 

def rasterize_df(
    df,
    value_col,
    x_col='x',
    y_col='y',
    resolution=10,
    method='linear',
    crs="EPSG:25830"  # adjust CRS as needed
):
    """
    Rasterize scattered data from a DataFrame into a 2D georeferenced grid (rioxarray.DataArray).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with x, y, and value columns.
    value_col : str
        Name of the column containing the values to rasterize.
    x_col : str
        Name of the column with x coordinates (default: 'x').
    y_col : str
        Name of the column with y coordinates (default: 'y').
    resolution : float
        Pixel resolution in the same units as x and y (e.g., meters).
    method : str
        Interpolation method: 'linear', 'nearest', or 'cubic'.
    crs : str or dict
        Coordinate reference system for the output raster.

    Returns
    -------
    da : rioxarray.DataArray
        Rasterized georeferenced 2D DataArray.
    """
    # Extract input data
    x = df[x_col].values
    y = df[y_col].values
    z = df[value_col].values

    # Define grid extent
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    # Create coordinate arrays
    xi = np.arange(xmin, xmax + resolution, resolution)
    yi = np.arange(ymin, ymax + resolution, resolution)
    xi_grid, yi_grid = np.meshgrid(xi, yi)

    # Interpolate scattered points onto grid
    zi = griddata((x, y), z, (xi_grid, yi_grid), method=method)

    # Create DataArray
    da = xr.DataArray(
        zi,
        dims=('y', 'x'),
        coords={'x': xi, 'y': yi},
        name=value_col
    )

    # Define affine transform for raster
    transform = Affine.translation(xmin, ymin) * Affine.scale(resolution, resolution)

    # Assign CRS and transform using rioxarray
    da = da.rio.write_crs(crs)
    da.rio.write_transform(transform, inplace=True)

    return da