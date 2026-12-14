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
project = 'Secca' # Secca MULTIWATER Sinnika

# Define all needed directories
dirs = [
    rootPath / 'figures' / project,
    rootPath / 'inverted' / project,
    rootPath / 'prepro' / project,
]
for d in dirs:
    d.mkdir(parents=True, exist_ok=True)
figPath, invertedDir, preproDir = dirs

ECmodel_file = 'Tcor_EC_binned_3d_RES_10_o_CS-L-BFGS-B-L2_no_fixed_conds_Agramon_EM.nc'
EC_model = xr.open_dataset(f'{invertedDir}/{ECmodel_file}')

#%%


# Determine number of layers
n_layers = int(EC_model.z.size)
n_cols = 2
n_rows = int(np.ceil(n_layers / n_cols))

fig, axs = plt.subplots(n_rows, n_cols, 
                        figsize=(6 * n_cols, 3 * n_rows),
                        sharex=True, 
                        sharey=True)
axs = axs.flatten()

vmin = 0
vmax = 35
extent = [
    float(EC_model.x.min()), 
    float(EC_model.x.max()), 
    float(EC_model.y.min()), 
    float(EC_model.y.max())
]

im = None
for i in range(n_layers):
    ax = axs[i]
    data2d = EC_model.isel(z=i)['EC_binned3d'].values
    alpha = EC_model.isel(z=i)['alpha_mask'].values
    im = ax.imshow(data2d, vmin=vmin, vmax=vmax, origin='lower',
                   extent=extent, 
                   # alpha=alpha, 
                   cmap='viridis')
    ax.set_title(f'z = {EC_model.z[i].values:.2f} m')
    # ax.set_xlim(extent[0], extent[1])
    # ax.set_ylim(extent[2], extent[3])

    # if gdf_Majadas_selec is not None:
    #     gdf_Majadas_selec.plot(ax=ax, edgecolor="red", facecolor="none", linewidth=1)

# Hide any extra subplot axes
for j in range(n_layers, len(axs)):
    axs[j].axis('off')

cbar_ax = fig.add_axes([0.92, 0.25, 0.02, 0.5])  # [left, bottom, width, height]
cbar = fig.colorbar(im, cax=cbar_ax, orientation='vertical')
cbar.set_label('EC')
plt.tight_layout()
fig.tight_layout(rect=[0, 0.1, 1, 1])  # leave room at bottom for colorbar
# fig.savefig(figPath / 'EC_layers_scaled.png', dpi=300)


#%%

EC_Tcor = EC_model["EC_Tcor"]
zones = uEM.classify_kmeans(EC_Tcor, n_clusters=3, var_name="zones_kmeans")
EC_model["zones_kmeans"] = zones

np.unique(zones)

fig, ax = plt.subplots()
# zones.isel(z=0).plot.imshow(cmap="coolwarm")
uEM.plot_discrete_zones(zones, z_index=0)
plt.title("KMeans Classification (Top Layer)")

#%%

# stats = df.groupby(['Depth', 'Zone'])['EC'].agg(['mean', 'std', 'count']).reset_index()
# print(stats)
