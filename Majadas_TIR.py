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

# ECmodel_file = 'EC_binned_3d_RES_10_o_CS-L-BFGS-B-L2_no_fixed_conds_Agramon_EM.nc'
ECmodel_file = 'EC_binned_3d_RES_30_o_CS-GPS-L2_fixed_conds_with_bounds.nc'

#%% Import EM dataset
logEM_Majadas = pd.read_csv(rootPath/'raw/log_EM_Majadas.csv',
                           sep=';'
                           )

EM_prepro_file_Majadas = 'MAJ_SM_merged' # MAJ_SM_merged MAJSM1 MAJ_Secca_merged
col2plot = ['HCP0.20', 'HCP0.33', 'HCP0.50', 'HCP0.72', 'HCP1.03', 'HCP1.50']
selec_survey = logEM_Majadas[logEM_Majadas['Filename'] == EM_prepro_file_Majadas]
CLH = selec_survey['Calib Height']
MODE = selec_survey['Coil config']  
filename = selec_survey['Filename'].values[0]

EC_binned_3d = xr.open_dataset(f'{invertedDir}/{ECmodel_file}')
EC_binned_3d['EC_binned3d'].isel(z=1).plot.imshow()
EC_binned_3d = EC_binned_3d.rio.write_crs(targetProjection)
resolutionEM_model = EC_binned_3d.rio.resolution()[0]

# EC_binned_3d.rio.crs
#%% Import shapefile study area

gdf_Majadas = gpd.read_file(rootPath/'shapefiles/Tech4Agro_AOIs.geojson')
gdf_Majadas = gdf_Majadas.to_crs(targetProjection)
names = ['multiwater','secca1','secca2']
for i, row in gdf_Majadas.iterrows():     
    single_gdf = gpd.GeoDataFrame([row], crs=gdf_Majadas.crs)
    name = names[i]
    single_gdf.to_file(rootPath / f"shapefiles/{name}.shp")
    
if project == 'Secca':
    gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/secca2.shp')
elif project == 'MULTIWATER':
    gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/multiwater.shp')
elif project == 'Sinnika':
    gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/secca2.shp')
    
#%%
# Load the DEM GeoTIFF
dem = rxr.open_rasterio(rootPath/'shapefiles/MDT02-ETRS89-HU30-0624-1-COB2.tif', masked=True)

# If it's a single band (typical for DEM), drop the band dimension
if "band" in dem.dims and dem.sizes["band"] == 1:
    dem = dem.squeeze("band", drop=True)

dem = dem.rio.reproject(targetProjection)
#%%

dem_clipped = dem.rio.clip(gdf_Majadas_selec.geometry, 
                           gdf_Majadas_selec.crs, drop=True)
# dem_clipped.plot.imshow()

#%%

# Define paths
main_path = f'{rawDir}/TIR/odm_orthophoto_main.tif'
seca_path = f'{rawDir}/TIR/odm_orthophoto_seca.tif'
large_path = f'{rawDir}/TIR/odm_orthophoto_afternoon.tif'

# Process with metadata
TIR_mainTW = uTIR.process_TIR_dataset(main_path, name='TIR_mainTW',
                                      crs=targetProjection)
TIR_secaArea = uTIR.process_TIR_dataset(seca_path, name='TIR_secaArea',
                                        crs=targetProjection)

#%%
TIR_large = uTIR.process_TIR_dataset(large_path, 
                                     name='TIR_large',
                                     crs=targetProjection
                                     )

TIR = TIR_large
TIR.rio.crs
EC_binned_3d.rio.crs

# Optional plot
# TIR_mainTW.plot.imshow(vmin=40, vmax=55, cmap='viridis_r')
# TIR_secaArea.plot.imshow(vmin=20, vmax=50, cmap='viridis_r')

# np.sum(TIR_large)

#%% 
# Convert to 1D array (if needed) and drop NaNs
data = TIR_mainTW.values.ravel()
data = data[~np.isnan(data)]

# Plot
plt.figure(figsize=(6, 6))
sns.boxplot(y=data, color="cornflowerblue", linewidth=1.5, width=0.4)
plt.title("Distribution of T_no_trees", fontsize=14, weight='bold')
plt.ylabel("Temperature (K)", fontsize=12)
plt.xticks([])
plt.grid(axis='y', linestyle="--", alpha=0.5)
sns.despine()

plt.tight_layout()
plt.show()


T_no_trees = TIR_mainTW.where((TIR_mainTW>40)&(TIR_mainTW<70))
# T_no_trees = TIR_mainTW.where(TIR_mainTW>40)
T_no_trees.plot.imshow(vmin=40, vmax=55, cmap='viridis_r')

print(T_no_trees.min(),T_no_trees.max())

#%% 

fig, ax = plt.subplots()
# TIR.plot.imshow(ax=ax)
EC_binned_3d['EC_binned3d'].isel(layer=0).plot.imshow(ax=ax)
EC_binned_3d['EC_binned3d'].isel(layer=1).plot.imshow(ax=ax)
EC_binned_3d['EC_binned3d'].isel(layer=2).plot.imshow(ax=ax)

#%%

# EC_binned_3d

# Reproject/resample TIR to match 'da' spatial resolution and grid
TIR_resampled = TIR.rio.reproject_match(EC_binned_3d['EC_binned3d']) #,dst_crs=TIR.rio.crs)
dem_resampled = dem.rio.reproject_match(EC_binned_3d['EC_binned3d'])

# dst_crs


# dem_clipped_resampled.plot.imshow()

#%%

# Create common mask
common_mask = (~np.isnan(TIR_resampled)) & (~np.isnan(EC_binned_3d['EC_binned3d'].isel(layer=1)))

# Mask data
T_masked = TIR_resampled.where(common_mask)
DEM_masked = dem_resampled.where(common_mask)
EC_masked = EC_binned_3d['EC_binned3d'].isel(layer=2).where(common_mask)

# Get coordinates for proper extent (assuming regular grid)
x = T_masked['x'].values
y = T_masked['y'].values
extent = [x.min(), x.max(), y.min(), y.max()]

# Plot using imshow
fig, axs = plt.subplots(1, 3, sharey=True)

im0 = axs[0].imshow(EC_masked.values, extent=extent, origin='lower',
                    cmap='viridis_r'
                    )
axs[0].set_title('EC')
fig.colorbar(im0, ax=axs[0], shrink=0.3)

im1 = axs[1].imshow(T_masked.values, extent=extent, origin='lower',
                    cmap='viridis_r'
                    )
axs[1].set_title('TIR')
fig.colorbar(im1, ax=axs[1], shrink=0.3)

im1 = axs[2].imshow(DEM_masked.values, extent=extent, origin='lower',
                    cmap='terrain'
                    )
axs[2].set_title('DEM')
fig.colorbar(im1, ax=axs[2], shrink=0.3)


# Overlay shapefile
# for i in range(2):
#     gdf_Agramon.plot(ax=axs[i], 
#                      edgecolor="black",
#                      facecolor='None',
#                      alpha=0.5)

plt.tight_layout()
plt.show()
fig.savefig(f'{figPath}/TIR_DEM_VS_EC.png')
    
#%%
fig, axs = plt.subplots(1, 2,
                        # figsize=(15,10)
                        )
# uEM.plot_temp_vs_conductivity(
#                             DEM_masked,
#                             EC_binned_3d,
#                             var_name='EC_binned3d',
#                             ax=axs
#                         )

uEM.plot_2d_vs_3d_layers(
    data2d=DEM_masked,
    data3d=EC_binned_3d,
    var_name='EC_binned3d',
    x_label='TIR (°C)',
    y_label='Apparent Conductivity (mS/m)',
    ax=axs
)

plt.tight_layout()
fig.savefig(f'{figPath}/1_1_DEM_EC.png')

#%%
# A = DEM_masked   # Replace 'T' with actual variable name
# B = EC_binned_3d['EC_binned3d'].isel(z=0)  # Replace 'EC' accordingly
# uEM.plot_normalized_difference(A, B)
# uEM.plot_ssim(A, B)
# r = uEM.compute_correlation(A, B)
# print(f'Correlation between normalized rasters: {r:.2f}')

#%%
fig, axs = plt.subplots(1, 2,
                        # figsize=(15,10)
                        )
# uEM.plot_temp_vs_conductivity(
#                             T_masked,
#                             EC_binned_3d,
#                             var_name='EC_binned3d',
#                             ax=axs
#                         )
uEM.plot_2d_vs_3d_layers(
    data2d=T_masked,
    data3d=EC_binned_3d,
    var_name='EC_binned3d',
    x_label='TIR (°C)',
    y_label='Apparent Conductivity (mS/m)',
    ax=axs
)

plt.tight_layout()
fig.savefig(f'{figPath}/1_1_TIR_EC.png')


results = []
for zi in EC_binned_3d.z:
    # Select the slice for the current z
    ec_slice = EC_binned_3d['EC_binned3d'].sel(z=zi)
    # Compute RMSE and MAE
    rmse = np.sqrt(np.mean((T_masked - ec_slice) ** 2)).values
    mae = np.mean(np.abs(T_masked - ec_slice)).values
    results.append({
        'z': float(zi.values),  # convert to float for easier use
        'RMSE': rmse,
        'MAE': mae
    })

# Create DataFrame
df_results = pd.DataFrame(results)

print(df_results)

#%% T_masked VS EC
# A = T_masked   # Replace 'T' with actual variable name
# B = EC_binned_3d['EC_binned3d'].isel(z=1)  # Replace 'EC' accordingly
# uEM.plot_normalized_difference(A, B)
# uEM.plot_ssim(A, B)
# r = uEM.compute_correlation(A, B)
# print(f'Correlation between normalized rasters: {r:.2f}')


#%%

# Create 3 subplots
fig, axs = plt.subplots(1, 2, sharey=True, figsize=(10, 5))

# Get extent for TIR
x = TIR['x'].values
y = TIR['y'].values
extent_TIR = [x.min(), x.max(), y.min(), y.max()]

# Get extent for TIR_resampled
x_res = TIR_resampled['x'].values
y_res = TIR_resampled['y'].values
extent_resampled = [x_res.min(), x_res.max(), y_res.min(), y_res.max()]

# Define shared color scale
vmin = 20
vmax = 50

# Plot TIR (original extent)
im0 = axs[0].imshow(TIR.values, 
                    extent=extent_TIR, origin='lower',
                    cmap='viridis', 
                    vmin=vmin, vmax=vmax)
axs[0].set_title('TIR')

# Plot TIR_resampled (resampled extent)
im1 = axs[1].imshow(TIR_resampled.values, extent=extent_resampled, origin='lower',
                    cmap='viridis', vmin=vmin, vmax=vmax)
axs[1].set_title('TIR_resampled')

# Apply xlim and ylim using each subplot's extent
axs[0].set_xlim(extent_resampled[0], extent_resampled[1])
axs[0].set_ylim(extent_resampled[2], extent_resampled[3])

axs[1].set_xlim(extent_resampled[0], extent_resampled[1])
axs[1].set_ylim(extent_resampled[2], extent_resampled[3])

# # Overlay shapefile
# for ax in axs:
#     gdf_Agramon.plot(ax=ax, edgecolor="black", facecolor='None', alpha=0.5)

# Add shared colorbar
cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.7])  # Adjusted for 3 plots
fig.colorbar(im1, cax=cbar_ax, label='T °C')

plt.tight_layout(rect=[0, 0, 0.92, 1])  # Leave room for colorbar
plt.show()
fig.savefig(f'{figPath}/TIR_resampling.png')

