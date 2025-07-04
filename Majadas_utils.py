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



#%%

def load_plot_shapefiles(plot_names, root_path):
    """
    Reads multiple shapefiles and merges them into a single GeoDataFrame.

    Parameters:
    - plot_names: list of shapefile names (without the `.shp` extension)
    - root_path: Path object or string pointing to the folder containing the shapefiles

    Returns:
    - A merged GeoDataFrame with an added 'PlotID' column
    """
    gdfs = []
    for name in plot_names:
        path = os.path.join(root_path, f"{name}.shp")
        gdf = gpd.read_file(path)
        gdf["PlotID"] = name
        gdfs.append(gdf)

    return gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=gdfs[0].crs)


def generate_random_points(gdf, n_points):
    minx, miny, maxx, maxy = gdf.total_bounds
    points = []
    while len(points) < n_points:
        random_point = Point(np.random.uniform(minx, maxx),
                             np.random.uniform(miny, maxy))
        if gdf.contains(random_point).any():
            points.append(random_point)
    return points

def generate_measurement_geodataframe(gdf_Agramon, n_points):
    geometry = generate_random_points(gdf_Agramon, n_points)

    # Simulated data
    now = datetime.now()
    data = {
        "Latitude": [pt.y for pt in geometry],
        "Longitude": [pt.x for pt in geometry],
        "Altitude": np.random.uniform(300, 500, n_points),  # example range in meters
        "Date": [(now + timedelta(days=i)).date() for i in range(n_points)],
        "Time": [(now + timedelta(minutes=15*i)).time().strftime('%H:%M:%S') for i in range(n_points)],
        "DOP": np.random.uniform(0.8, 2.5, n_points),
        "Satelites": np.random.randint(4, 12, n_points),
    }

    # Add conductivity and in-phase values for 6 sensors
    for i in range(1, 7):
        data[f"Cond.{i} [mS/m]"] = np.random.uniform(10, 50, n_points)
        data[f"Inph.{i} [ppt]"] = np.random.uniform(-5, 5, n_points)

    data["Note"] = random.choices(["", "rocky", "wet area", "slope"], k=n_points)

    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(data, geometry=geometry, crs=gdf_Agramon.crs)
    return gdf

def plot_conductivity_sensors(gdf, coils, axes):
    """
    Plots conductivity values (Cond.1 to Cond.6) on the given axes.
    
    Parameters:
    - gdf: GeoDataFrame with columns Cond.1 to Cond.6
    - axes: list or array of matplotlib Axes objects (length 6)
    """
    for i in range(0, len(coils)):
        gdf.plot(ax=axes[i], column=f"{coils[i]}",
                 cmap="viridis", legend=True, markersize=1)
        axes[i].set_title(f"{coils[i]} [mS/m]")
        # axes[i-1].axis('off')

def extract_treatment(plot_id: str) -> str:
    plot_id_lower = plot_id.lower()
    if "fascine" in plot_id_lower:
        return "PostFirefascine"
    elif "mulching" in plot_id_lower:
        return "Mulching"
    elif "control" in plot_id_lower:
        return "Control"
    else:
        return "Unknown"


def assign_treatments(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["Treatment"] = gdf["PlotID"].apply(extract_treatment)
    return gdf


def spatially_join_treatments(gdf_measurements: gpd.GeoDataFrame, 
                               gdf_plots: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    joined = gpd.sjoin(
        gdf_measurements, 
        gdf_plots[["geometry",'PlotID',"Treatment"]],
        how="left",
        predicate="within"
    )
    return joined

def compute_conductivity_stats(cols,gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    # cond_cols = [f"Cond.{i} [mS/m]" for i in range(1, 7)]
    # cond_cols = [f"Cond.{i} [mS/m]" for i in range(1, 7)]
    stats = gdf.groupby("Treatment")[cols].agg(['mean', 'std', 'min', 'max'])
    stats.columns = ['_'.join(col) for col in stats.columns]  # flatten MultiIndex
    return stats.reset_index()


def load_dtm_stack(root_path, plot_names):
    """
    Load multiple DTM rasters into an xarray.Dataset.

    Parameters:
    - root_path (Path): root directory where DTM subfolders are located.
    - plot_names (list): list of plot names, used to label each DTM layer.

    Returns:
    - xarray.Dataset: stacked DTM data with plot names as variable keys.
    """
    dtm_layers = {}

    for i, name in enumerate(plot_names, start=1):
        dtm_path = root_path / f"DTMplots/dtmplot{i}" / "w001001.adf"
        dtm = rxr.open_rasterio(dtm_path, masked=True).squeeze()
        dtm.name = name  # give the DataArray a meaningful name
        dtm_layers[name] = dtm

    # Combine all into a dataset
    ds = xr.Dataset(dtm_layers)

    return ds

def extract_dtm_values(ds_dtm, gdf_measurements):
    """
    For each point in gdf_measurements, extract DTM values from ds_dtm
    for the corresponding plot.

    Assumes:
    - gdf_measurements has a column 'PlotID' matching ds_dtm variable names.
    - Both datasets are in the same CRS and units.
    """
    # Ensure CRS match
    assert gdf_measurements.crs == ds_dtm.rio.crs, "CRS mismatch! Reproject first."

    # Prepare a list to store extracted results
    extracted_rows = []

    # Loop over plots (variables in ds_dtm)
    for plot_name in ds_dtm.data_vars:
        # Select points corresponding to this plot
        pts = gdf_measurements[gdf_measurements["PlotID"] == plot_name]

        if pts.empty:
            continue

        # Extract elevation values for each point:
        dtm = ds_dtm[plot_name]

        for idx, row in pts.iterrows():
            x, y = row.geometry.x, row.geometry.y
            # Extract DTM value using .sel with method='nearest'
            elev = dtm.sel(x=x, y=y, method='nearest').values.item()

            # Append extracted data with original row info plus elevation
            data = row.to_dict()
            data['Elevation'] = elev
            extracted_rows.append(data)

    # Build DataFrame with all extracted points + elevation
    df = pd.DataFrame(extracted_rows)

    return df



def imshow_cond_by_elevation_treatment(df, cond_col="Cond.1 [mS/m]", 
                                       elevation_col="Elevation", 
                                       treatment_col="Treatment", 
                                       bins=10,
                                       ax=None):
    # Ensure elevation is numeric
    df[elevation_col] = pd.to_numeric(df[elevation_col], errors='coerce')
    df = df.dropna(subset=[elevation_col, cond_col, treatment_col])
    
    # Create elevation bins
    df["ElevationBin"] = pd.cut(df[elevation_col], bins=bins)

    # Pivot table: rows = elevation bins, columns = treatments, values = mean conductivity
    pivot = df.pivot_table(index="ElevationBin", columns=treatment_col, values=cond_col, aggfunc='mean')
    
    # Replace NaN with some value (e.g., 0 or np.nan)
    data = pivot.fillna(np.nan).values
    
    # Plot with imshow
    cax = ax.imshow(data, aspect='auto', interpolation='nearest', cmap='viridis')
    
    # Axis labels and ticks
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha='right')
    
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([str(bin) for bin in pivot.index])
    
    ax.set_xlabel("Treatment")
    ax.set_ylabel(f"{elevation_col} bins")
    ax.set_title(f"Mean {cond_col} by Elevation and Treatment")
    
    plt.tight_layout()
    return cax


def plot_interpolated_conductivity(gdf, coils,
                                   axes, 
                                   method='cubic', 
                                   grid_res=20,
                                   vmin=0, vmax=50,
                                   ):
    """
    Interpolates and plots conductivity values (Cond.1 to Cond.6) using imshow.
    
    Parameters:
    - gdf: GeoDataFrame with columns Cond.1 to Cond.6
    - axes: list or array of matplotlib Axes objects (length 6)
    - method: interpolation method ('linear', 'nearest', 'cubic')
    - grid_res: resolution of the interpolation grid
    """
    x = gdf.geometry.x.values
    y = gdf.geometry.y.values
    
    # Define grid
    xi = np.linspace(x.min(), x.max(), grid_res)
    yi = np.linspace(y.min(), y.max(), grid_res)
    xi, yi = np.meshgrid(xi, yi)
    
    for i in range(0, 6):
        col = f"{coils[i]}"
        z = gdf[col].values
        zi = griddata((x, y), z, (xi, yi), method=method)
        
        im = axes[i].imshow(zi, extent=(x.min(), x.max(), y.min(), y.max()),
                              origin='lower', cmap='viridis', aspect='auto',
                              vmin=vmin,vmax=vmax)
        axes[i].set_title(col)
        plt.colorbar(im, ax=axes[i])
        
#%%

