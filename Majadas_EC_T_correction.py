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

# ECmodel_file = 'EC_binned_3d_RES_10_o_CS-L-BFGS-B-L2_no_fixed_conds_Agramon_EM.nc'
# ECmodel_file = 'EC_binned_3d_RES_2_o_CS-L-BFGS-B-L2_no_fixed_conds_Agramon_EM.nc'
# ECmodel_file = 'EC_binned_3d_RES_2_o_CS-L-BFGS-B-L2_no_fixed_conds_Agramon_EM.nc'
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

#%% Import shapefile study area

gdf_Majadas = gpd.read_file(rootPath/'shapefiles/Tech4Agro_AOIs.geojson')
gdf_Majadas = gdf_Majadas.to_crs(targetProjection)
names = ['multiwater','secca1','secca2']
for i, row in gdf_Majadas.iterrows():     
    single_gdf = gpd.GeoDataFrame([row], crs=gdf_Majadas.crs)
    name = names[i]
    single_gdf.to_file(rootPath / f"shapefiles/{name}.shp")
    
gdf_Majadas_selec, window, resolution = MajUtils.get_project_settings(project, rootPath)   

#%%
# Load the DEM GeoTIFF
dem = rxr.open_rasterio(rootPath/'shapefiles/MDT02-ETRS89-HU30-0624-1-COB2.tif', masked=True)

# If it's a single band (typical for DEM), drop the band dimension
if "band" in dem.dims and dem.sizes["band"] == 1:
    dem = dem.squeeze("band", drop=True)

dem = dem.rio.reproject(targetProjection)
#%%

if gdf_Majadas_selec is not None:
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
TIR = TIR_mainTW

mask_T_no_trees =(TIR>40)&(TIR<70)
TIR_no_trees = TIR.where(mask_T_no_trees)

# TIR.plot.imshow()
# mask_T_no_trees.plot.imshow()

TIR_no_trees.plot.imshow()
plt.savefig(f'{figPath}/T_noTrees_boxplot.png')

# Reproject/resample TIR to match 'da' spatial resolution and grid
TIR_resampled = TIR.rio.reproject_match(EC_binned_3d['EC_binned3d'])
TIR_resampled_no_trees = TIR_no_trees.rio.reproject_match(EC_binned_3d['EC_binned3d'])
dem_resampled = dem.rio.reproject_match(EC_binned_3d['EC_binned3d'])

# Mask EC_binned_3d where TIR_resampled_no_trees is NaN
masktrees = ~np.isnan(TIR_resampled_no_trees)
EC_binned_3d_no_trees = EC_binned_3d.where(masktrees)
# EC_binned_3d_no_trees['EC_binned3d'].isel(z=0).plot.imshow()
# EC_binned_3d['EC_binned3d'].isel(z=0).plot.imshow()

#%%

import xarray as xr
import pandas as pd
import numpy as np

def compare_ec_with_without_trees_masked(ds, var_name="EC_binned3d", masktrees=None):
    """
    Compare EC values for areas with and without trees using a boolean mask.

    Parameters:
    - ds: xarray.Dataset containing var_name and already masked version (e.g. no trees)
    - var_name: name of EC variable in the dataset
    - masktrees: xarray.DataArray of shape (y, x) or (y, x, z) where True = with trees

    Returns:
    - pd.DataFrame: comparison table by depth
    """
    depths = ds.z.values
    records = []

    for i, depth in enumerate(depths):
        ec_with = ds[var_name].isel(z=i).values.flatten()
        ec_without = ds[var_name].where(masktrees).isel(z=i).values.flatten()

        for ec_w, ec_wo in zip(ec_with, ec_without):
            if not np.isnan(ec_w) or not np.isnan(ec_wo):
                records.append({
                    "depth": depth,
                    "EC_with_trees": ec_w,
                    "EC_without_trees": ec_wo
                })

    return pd.DataFrame(records)

# Create the DataFrame
df_ec_comparison = compare_ec_with_without_trees_masked(
    EC_binned_3d,
    var_name="EC_binned3d",
    masktrees=masktrees
)

masktrees.plot.imshow()
# Save to CSV
# df_ec_comparison.to_csv("EC_with_vs_without_trees_by_depth.csv", index=False)
# print("✅ CSV exported:", df_ec_comparison.shape)


# Group by depth and compute summary statistics
stats = df_ec_comparison.groupby("depth").agg({
    "EC_with_trees": ["mean", "std", "median"],
    "EC_without_trees": ["mean", "std", "median"]
})

# # Export summary stats
# df_ec_comparison.groupby("depth").agg(["mean", "std", "median"]).to_csv("EC_summary_stats_by_depth.csv")

# Melt for seaborn
df_melted = df_ec_comparison.melt(id_vars="depth", 
                                  value_vars=["EC_with_trees", "EC_without_trees"],
                                  var_name="Vegetation", value_name="EC").dropna()

# Plot
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
sns.boxplot(data=df_melted, x="depth", y="EC", hue="Vegetation")
plt.title("EC by depth: With vs Without Trees")
plt.tight_layout()
plt.savefig("EC_boxplot_masked_by_depth.png", dpi=300)
plt.show()


#%% 
# Convert to 1D array (if needed) and drop NaNs
data = TIR_mainTW.values.ravel()
data = data[~np.isnan(data)]

# Plot
fig, ax = plt.subplots(figsize=(6, 6))
sns.boxplot(y=data, color="cornflowerblue", linewidth=1.5, width=0.4)
plt.title("Distribution of T_no_trees", fontsize=14, weight='bold')
plt.ylabel("Temperature (°C)", fontsize=12)
plt.xticks([])
plt.grid(axis='y', linestyle="--", alpha=0.5)
sns.despine()
plt.tight_layout()
plt.show()
fig.savefig(f'{figPath}/T_noTrees_boxplot.png')

fig, ax = plt.subplots(figsize=(6, 6))
T_no_trees = TIR_mainTW.where((TIR_mainTW>40)&(TIR_mainTW<70))
T_no_trees.plot.imshow(vmin=40, vmax=60, cmap='viridis_r')
fig.savefig(f'{figPath}/T_noTrees.png')

print(T_no_trees.min(),T_no_trees.max())

#%%

# Example usage:

# Suppose T_surface is your DataArray with dims ('y', 'x')
# And depths are 5 levels: z = [0, 1, 2, 3, 4] meters
# Assume temperature decreases 0.5 °C per meter depth

# T_surface = ... your xarray.DataArray with dims (y, x)
# z = np.array([0, 1, 2, 3, 4])
z = EC_binned_3d_no_trees.z.values
slope = -1.5  # °C per meter (decreasing with depth)

# Compute T at all depths
T_3d = uEM.apply_linear_depthZ_T_gradient(T_no_trees, z, slope)
print(T_3d)

n_depths = len(z)
ncols = 3
nrows = (n_depths + 1 + ncols - 1) // ncols  # +1 for surface

fig, axs = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows))
axs = axs.flatten()

# Plot surface temperature
im = T_no_trees.plot.imshow(ax=axs[0], vmin=40, vmax=60, cmap='viridis')
axs[0].set_title('Surface Temperature')

# Plot each depth slice
for i in range(n_depths):
    ax = axs[i+1]
    im = T_3d.isel(z=i).plot.imshow(ax=ax, vmin=40, vmax=60, cmap='viridis')
    ax.set_title(f'Temperature at z={z[i]:.2f} m')

# Remove unused axes
for j in range(n_depths+1, len(axs)):
    fig.delaxes(axs[j])

plt.tight_layout()


#%% 
import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 2, sharey=True, figsize=(10, 5))

# Plot TIR with colorbar disabled
im = TIR_no_trees.plot.imshow(vmin=40, 
                     vmax=60, 
                     cmap='viridis_r',
                     ax=axs[0],
                     add_colorbar=False
                     )

TIR_resampled_no_trees.plot.imshow(vmin=40, 
                          vmax=60, 
                          cmap='viridis_r',
                          ax=axs[1],
                          add_colorbar=False
                          )

# Prepare EC for scatter plotting
EC = EC_binned_3d['EC_binned3d'].isel(z=0)
EC_stacked = EC.stack(points=('y', 'x')).dropna('points')

# Scatter and shapefile overlays
for i in range(2):
    axs[i].scatter(
        EC_stacked['x'],
        EC_stacked['y'],
        c='r',
        s=1
    )
    if gdf_Majadas_selec is not None:
        gdf_Majadas_selec.plot(ax=axs[i], edgecolor="black", facecolor='None', alpha=0.5)
        axs[i].set_title('')

# Add colorbar using custom rect
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('T (°C)')

axs[0].set_aspect('equal')  # or 'auto', 'equal', etc.
# axs[1].set_aspect('equal')  # or 'auto', 'equal', etc.

plt.tight_layout(rect=[0, 0, 0.9, 1])  # Leave room for colorbar on the right
fig.savefig(f'{figPath}/T_VS_EC_grid_positionning_res{resolutionEM_model}.png')



#%% 

fig, ax = plt.subplots()
EC_binned_3d['EC_binned3d'].isel(z=1).plot.imshow(ax=ax)
fig.savefig(f'{figPath}/EC_binned3d_res{resolutionEM_model}.png')

#%%
# hh
T_3d = uEM.apply_linear_depthZ_T_gradient(TIR_resampled_no_trees, z, slope)


EC_binned_3d_no_trees = uEM.apply_temperature_correction(EC=EC_binned_3d_no_trees, 
                                                        T=T_3d, 
                                                        a=0.02,
                                                        tref=20, 
                                                        T_in_kelvin=True)

fig, axes = plt.subplots(1, 3, sharey=True, figsize=(18, 6))
uEM.plot_EC_correction(EC_binned_3d_no_trees['EC_binned3d'], 
                       EC_binned_3d_no_trees['EC_Tcor'], 
                       vmin=0, vmax=50,
                       ax=axes
                       )
fig.savefig(f'{figPath}/TIR_VS_EC_correction_res{resolutionEM_model}.png')

EC_binned_3d_no_trees.to_netcdf(f'{invertedDir}/Tcor_{ECmodel_file}')
