#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  5 15:03:34 2025
"""

import os
import numpy as np
import sys
import pandas as pd
# sys.path.insert(0,'../src/') # this add the emagpy/src directory to the PATH
from emagpy import Problem # import the main Problem class from emagpy
from matplotlib import pyplot as plt
from pathlib import Path 
import Majadas_utils as MajUtils
from shapely.geometry import Point
import geopandas as gpd
import seaborn as sns
import rioxarray as rxr
from rasterio.enums import Resampling
import matplotlib.pyplot as plt
import xarray as xr

from geoutils import uTIR 
from geoutils import uEM 
import numpy as np

#%%
plt.close('all')
rootPath = Path('.')
preproDir = rootPath / 'prepro'
rawDir = rootPath / 'raw/'

targetProjection='EPSG:32629'
project = 'MULTIWATER' # Secca MULTIWATER Sinnika

# Define all needed directories
dirs = [
    rootPath / 'figures' / project,
    rootPath / 'inverted' / project,
    rootPath / 'prepro' / project,
]
for d in dirs:
    d.mkdir(parents=True, exist_ok=True)
figPath, invertedDir, preproDir = dirs

# ECmodel_file = 'Tcor_EC_binned_3d_RES_10_o_CS-L-BFGS-B-L2_no_fixed_conds_Agramon_EM.nc'
ECmodel_file = 'EC_binned_3d_RES_30_o_CS-GPS-L2_fixed_conds_with_bounds.nc'
EC_model = xr.open_dataset(f'{invertedDir}/{ECmodel_file}')

#%%


soil = Soil(bulk_ec=[0.2,0.3], 
            )
water = predict.Water(soil) 
                
#%%

ECmodel_file = 'EC_binned_3d_RES_30_o_CS-GPS-L2_fixed_conds_with_bounds.nc'
EC_model = xr.open_dataset(f'{invertedDir}/{ECmodel_file}')

# Apply model to entire volume
EC_model_with_smc = uEM.apply_wunderlich_to_model(EC_model,
                                                  clay= 10.0,
                                                  porosity= 0.4,
                                                  water_ec= 0.5,
                                                  # salinity 
                                                  # sand = 50
                                                  )

#%%

import xarray as xr
import numpy as np
from scipy.optimize import root_scalar

def smc_to_pressure_head(smc, theta_r=0.045, theta_s=0.43, alpha=0.08, n=1.56):
    """
    Convert soil moisture content (theta) to pressure head (h, in meters) using Van Genuchten model.
    """
    m = 1 - 1 / n

    def func(h):
        h = np.abs(h)
        theta = theta_r + (theta_s - theta_r) / ((1 + (alpha * h) ** n) ** m)
        return theta - smc

    try:
        sol = root_scalar(func, bracket=[1e-3, 1e5], method='brentq')
        return -sol.root / 100 if sol.converged else np.nan  # return h in meters
    except Exception:
        return np.nan


# Vectorized version
def apply_van_genuchten_to_dataset(ds, smc_var='SMC', new_varname='PressureHead',
                                    theta_r=0.045, theta_s=0.43, alpha=0.08, n=1.56):
    smc_data = ds[smc_var].values
    pressure_head = np.full_like(smc_data, np.nan)

    it = np.nditer(smc_data, flags=['multi_index'])
    for val in it:
        idx = it.multi_index
        pressure_head[idx] = smc_to_pressure_head(val, theta_r, theta_s, alpha, n)

    # Add result to the dataset
    ds[new_varname] = (ds[smc_var].dims, pressure_head)
    ds[new_varname].attrs['units'] = 'm'
    ds[new_varname].attrs['long_name'] = 'Soil Water Pressure Head'
    return ds

def pressure_head_to_hpa(pressure_head_m):
    """
    Convert pressure head in meters to pressure in hPa.
    """
    return 9.81 * pressure_head_m * 10  # hPa


EC_model_with_head = apply_van_genuchten_to_dataset(EC_model_with_smc, smc_var='SMC')


EC_model_with_head['Pressure_hPa'] = 9.81 * EC_model_with_head['PressureHead'] * 10
EC_model_with_head['Pressure_hPa'].attrs['units'] = 'hPa'
EC_model_with_head['Pressure_hPa'].attrs['long_name'] = 'Soil Water Pressure'

#%%
fig, axs, im = uEM.plot_3d_layers(
    ds=EC_model_with_smc,
    variable_name='SMC',
    cmap='viridis',
    figPath=None,
    label='predicted water (%)',
    # gdf=gdf_Majadas_selec,
    colorbar=True
)

plt.tight_layout()
# fig.savefig(figPath / f"EC_layers_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.png", 
#             dpi=300, bbox_inches='tight')
#%%
fig, axs, im = uEM.plot_3d_layers(
    ds=EC_model_with_head,
    variable_name='Pressure_hPa',
    cmap='plasma',
    figPath=None,
    label='pressure head (hPa)',
    # gdf=gdf_Majadas_selec,
    colorbar=True
)

plt.tight_layout()
# fig.savefig(figPath / f"EC_layers_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.png", 
#             dpi=300, bbox_inches='tight')

fig, axs, im = uEM.plot_3d_layers(
    ds=EC_model_with_head,
    variable_name='Pressure_hPa',
    cmap='plasma',
    figPath=None,
    label='pressure head (hPa)',
    # gdf=gdf_Majadas_selec,
    vmin=-40e3,
    colorbar=True
)

plt.tight_layout()

#%%

# Apply model to entire volume

# EC_model_ensemble = uEM.generate_smc_ensemble(
#     EC_model,
#     clay_range=(5, 30),
#     porosity_range=(0.3, 0.5),
#     n_ensemble=16  # e.g. 4x4 grid
# )

#%%

import xarray as xr

# Assuming EC_model is already loaded, e.g.:
# EC_model = xr.open_dataset('path_to_your_EC_model.nc')

# Call the function to generate SMC ensemble with Gaussian sampled parameters
EC_model_ensemble = uEM.generate_smc_ensemble_gaussian(
    EC_model=EC_model,
    ec_var='EC_binned3d',
    clay_mean=17.5,
    clay_std=5.0,
    porosity_mean=0.4,
    porosity_std=0.05,
    water_ec=0.5,
    n_ensemble=16,
    new_varname='SMC_ensemble'
)

# Now EC_model_ensemble contains:
# - 'SMC_ensemble' variable with dimensions (ensemble, y, x, z)
# - 'clay' and 'porosity' variables indexed by 'ensemble'

print(EC_model_ensemble)

# # Example: Access ensemble member 0 soil moisture content profile at y=10, x=20
# smc_profile = EC_model_ensemble['SMC_ensemble'].isel(ensemble=0, y=10, x=10)
# print(smc_profile.values)


#%%

import matplotlib.pyplot as plt

def plot_smc_histograms_by_layer(ds: xr.Dataset, 
                                  var: str = 'SMC_ensemble', 
                                  bins: int = 50):
    """
    Plots histograms of soil moisture content (SMC) grouped by depth layer (z).

    Parameters:
    -----------
    ds : xr.Dataset
        Dataset containing the ensemble SMC data.
    var : str
        Variable name of the SMC ensemble data.
    bins : int
        Number of bins in the histogram.
    """
    smc = ds[var]  # shape: (ensemble, y, x, z)
    n_layers = smc.sizes['z']
    
    fig, axs = plt.subplots(n_layers, 1, figsize=(6, 2.5 * n_layers), sharex=True)
    if n_layers == 1:
        axs = [axs]  # Ensure iterable

    for i in range(n_layers):
        data = smc.isel(z=i).values.flatten()
        data = data[~np.isnan(data)]

        axs[i].hist(data, bins=bins, color='skyblue', edgecolor='k')
        axs[i].set_title(f'SMC Histogram - Layer {i}')
        axs[i].set_ylabel('Frequency')
        axs[i].grid(True, linestyle='--', alpha=0.6)
    
    axs[-1].set_xlabel('Volumetric Soil Moisture (VWC)')
    plt.tight_layout()
    plt.show()



plot_smc_histograms_by_layer(EC_model_ensemble, var='SMC_ensemble')


#%%
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

def plot_ensemble_parameter_histograms(ds: xr.Dataset, params: list = None, bins: int = 30, col_wrap: int = 3):
    """
    Plot histograms of ensemble parameters (e.g., porosity, clay, sand) using Seaborn.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing the ensemble dimension and parameters.
    params : list of str, optional
        List of parameter variable names in the dataset to plot. If None, all variables are plotted.
    bins : int
        Number of bins in histograms.
    col_wrap : int
        Number of subplots per row.
    """
    if params is None:
        params = list(ds.data_vars.keys())

    # Convert to long-format DataFrame
    df = ds[params].to_dataframe().reset_index()

    # Melt DataFrame for Seaborn
    df_melted = df.melt(id_vars=['ensemble'], value_vars=params,
                        var_name='Parameter', value_name='Value').dropna()

    # Plot
    g = sns.displot(
        data=df_melted,
        x='Value',
        col='Parameter',
        col_wrap=col_wrap,
        bins=bins,
        facet_kws=dict(sharex=False, sharey=False),
        color='mediumseagreen',
        edgecolor='black'
    )

    g.set_titles("{col_name}")
    g.set_axis_labels("Value", "Frequency")
    plt.tight_layout()
    plt.show()


plot_ensemble_parameter_histograms(EC_model_ensemble)


