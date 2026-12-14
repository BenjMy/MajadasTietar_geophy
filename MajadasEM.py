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
from geoutils import uGridOp
 
#%%
plt.close('all')
rootPath = Path('.')
rawDir = rootPath / 'raw/EM6L/'
targetProjection='EPSG:32629'
project = 'Secca' # Secca MULTIWATER Sinnika_Hi Sinnika_Low
EM_prepro_file_Majadas = 'MAJ_Secca_merged' # MAJ_SM_merged MAJSM1 MAJ_Secca_merged SINEA1 SINEA2
col2plot = ['HCP0.20', 'HCP0.33', 'HCP0.50', 'HCP0.72', 'HCP1.03', 'HCP1.50']

# Define all needed directories
dirs = [
    rootPath / 'figures' / project,
    rootPath / 'inverted' / project,
    rootPath / 'prepro' / project,
]
for d in dirs:
    d.mkdir(parents=True, exist_ok=True)
figPath, invertedDir, preproDir = dirs


#%%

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
elif 'Sinnika' in project:
    gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/secca2.shp')

    # gdf_Majadas_selec = gdf_Majadas.loc[2]
    # gdf_Majadas_selec.crs = targetProjection
    
    
#%%
import pandas as pd

logEM_Majadas = pd.read_csv(rootPath/'raw/log_EM_Majadas.csv',
                           sep=';'
                           )
logEM_Majadas.columns


#%%

import rioxarray

# Load the DEM GeoTIFF
dem = rioxarray.open_rasterio(rootPath/'shapefiles/MDT02-ETRS89-HU30-0624-1-COB2.tif', masked=True)

# If it's a single band (typical for DEM), drop the band dimension
if "band" in dem.dims and dem.sizes["band"] == 1:
    dem = dem.squeeze("band", drop=True)

dem = dem.rio.reproject(targetProjection)

dem.min()
dem.max()

dem_masked = dem.where(dem <= 300)

dem.min()
dem_masked.rio.to_raster(rootPath/'shapefiles/dem_masked_300m.tif')


    
# Optional: check the CRS, resolution, and extent
# print(dem.rio.crs)
# print(dem.rio.resolution())
# print(dem.rio.bounds())

#%%

dem_clipped = dem.rio.clip(gdf_Majadas_selec.geometry, 
                           gdf_Majadas_selec.crs, drop=True)
# dem_clipped.plot.imshow()


#%%
selec_survey = logEM_Majadas[logEM_Majadas['Filename'] == EM_prepro_file_Majadas]
CLH = selec_survey['Calib Height']
MODE = selec_survey['Coil config']  
filename = EM_prepro_file_Majadas

#%%
k = Problem() # this create the main object
k.importGF(
            fnameHi=f'{preproDir}/{filename}.DAT', #
            device='CMD Mini-Explorer 6L',
            hx=CLH, 
            # calib=selec_survey['Calib Height'].values[0], 
            calib='F-0m',
            # targetProjection='EPSG:32630'
           )

# k.convertFromCoord(
#                     targetProjection=gdf_Majadas_selec.crs
#                     )
k.convertFromCoord(
                    targetProjection='EPSG:32629'
                    )

k.surveys[0].df.columns
k.rollingMean(window=4)
# k.surveys[0].df['x'] = k.surveys[0].df['longitude']
# k.surveys[0].df['y'] = k.surveys[0].df['latitude']

# k.filterRepeated()
# k.filterRange(0,50)
k.filterPercentile(qmin=1, qmax=99)
# k.filterBearing(30,35)

# k.show()
# k.crossOverPointsDrift()
fig, ax = plt.subplots()
k.showMap(
    coil=col2plot[0],
    contour=False,
    pts=True,
    ax=ax,
)

k.driftCorrection(radius=2,apply=True)

fig, ax = plt.subplots()
k.showMap(
    coil=col2plot[0],
    contour=False,
    pts=True,
    ax=ax,
)
k.crossOverPointsError()

k.surveys[0].df.to_csv(f'{preproDir}/corDrift_{filename}.DAT',sep='\t', index=False)

#%%

# Data setup
df = k.surveys[0].df  # DataFrame with 'x', 'y' and coil columns (e.g. col2plot)

# Get centroid coords for overlaying gdf_Majadas
gdf_Majadas['x'] = gdf_Majadas.geometry.centroid.x
gdf_Majadas['y'] = gdf_Majadas.geometry.centroid.y

# Plotting
fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(10, 6))
axes = axes.flatten()

for i, col in enumerate(col2plot):
    ax = axes[i]

    # Scatter plot of EM data points, colored by coil value
    sc = ax.scatter(
        df['x'], df['y'],
        c=df[col],
        cmap='viridis',
        s=1,
        # edgecolor='k',
        # linewidth=0.2,
        # vmin=df[col2plot].min().min(),  # consistent color scale
        # vmax=df[col2plot].max().max()
    )


    gdf_Majadas_selec.plot(ax=ax, 
                            edgecolor='red',
                            facecolor='none'
                            )

    ax.set_title(col, fontsize=10)
    ax.set_aspect('equal')

# Colorbar (shared)
cbar = fig.colorbar(sc, ax=axes.tolist(), orientation='vertical',
                    fraction=0.025, pad=0.2)
cbar.set_label('Apparent Conductivity (mS/m)', fontsize=10)

plt.suptitle(f'EM 6L Coil Height: {CLH} ; Mode: {MODE}')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig(f'{rootPath}/figures/{project}_EM_ECa_map.png', dpi=300)


#%%
coil = col2plot[4]
fig, ax = plt.subplots()
da = uGridOp.rasterize_df(df, value_col=coil,
                           resolution=1, 
                           method='nearest', 
                           crs=targetProjection
                           )
# da.rio.to_raster("HCP0_20_10m.tif")  # save as GeoTIFF
da.plot(ax=ax)  # quick visualization with xarray/matplotlib
gdf_Majadas_selec.plot(ax=ax, 
                        edgecolor='red',
                        facecolor='none'
                        )

#%%

# resolutions = [1, 10, 30, 100]
resolutions = [1, 10, 30]
selected_cols = [col2plot[i] for i in [1, 3, 5]]

for i, col in enumerate(selected_cols):
    fig, axes = plt.subplots(1, 3, 
                             figsize=(15, 5), 
                             constrained_layout=True)

    plots = []
    for j, res in enumerate(resolutions):
        ax = axes[j]
        da = uGridOp.rasterize_df(df, value_col=coil,
                                   resolution=res, 
                                   method='nearest', 
                                   crs=targetProjection
                                   )

        da.rio.to_raster(rootPath/f'figures/{project}/{project}_EM_ECa_map_res{res}_col{col}.tif')

        # da = uGridOp.bin_points_to_ds_grid(df, col=col, 
        #                                  resolution=res,
        #                                  crs=targetProjection)

        # Plot with colorbar suppressed
        im = da.plot(ax=ax, cmap='viridis', add_colorbar=False)
        plots.append(im)

        gdf_Majadas_selec.plot(ax=ax, 
                               edgecolor='red',
                               facecolor='none',
                               linewidth=1)
        ax.set_title(f"{col} @ {res} m")

    # Create a colorbar from the first plot
    cbar = fig.colorbar(plots[0], ax=axes, orientation='vertical', fraction=0.02, pad=0.02)
    cbar.set_label('Apparent Conductivity (mS/m)', fontsize=10)

    fig.suptitle(f"EM Conductivity Map: {col}", fontsize=14)
    fig.savefig(rootPath / f'figures/{project}_EM_ECa_map_{col}.png', dpi=300)
    plt.show()
    plt.close(fig)


#%%

# dem_coarse = dem_clipped.rio.reproject(
#     dem_clipped.rio.crs,
#     resolution=da.rio.resolution(),
#     resampling=Resampling.average
# )


# fig, axes = plt.subplots(1, 3, figsize=(12, 8))
# axes = axes.flatten()

# for i, col in enumerate(selected_cols):
#     ax = axes[i]

#     # Bin points into raster matching DEM
#     da = MajUtils.bin_points_to_grid(df, col=col, 
#                                      resolution=dem_coarse.rio.resolution()[0],
#                                      crs=targetProjection
#                                      )   
#     # Clip DEM and reproject to match da
#     dem_clipped_match = dem_clipped.rio.clip_box(*da.rio.bounds())
#     dem_resampled = dem_clipped_match.rio.reproject_match(da)

#     # Drop NaNs and flatten for 1:1 comparison
#     valid_mask = (~np.isnan(da.values)) & (~np.isnan(dem_resampled.values))
#     x = dem_resampled.values[valid_mask].flatten()
#     y = da.values[valid_mask].flatten()

#     # 1:1 Scatter plot
#     ax.scatter(x, y, s=2, color='k')
    
#     # 1:1 red line
#     min_val = min(x.min(), y.min())
#     max_val = max(x.max(), y.max())
#     # ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='1:1 line')

#     # R² and regression
#     # Fit linear regression (numpy)
#     coeffs = np.polyfit(x, y, 1)
#     y_pred = np.polyval(coeffs, x)

#     # R² calculation
#     ss_res = np.sum((y - y_pred) ** 2)
#     ss_tot = np.sum((y - np.mean(y)) ** 2)
#     r2 = 1 - ss_res / ss_tot

#     ax.text(0.05, 0.95, f'$R^2$ (fit): {r2:.2f}', transform=ax.transAxes, fontsize=9, verticalalignment='top')

#     ax.set_title(col)
#     ax.set_xlabel('DEM (m)')
#     ax.set_ylabel('Conductivity (mS/m)')
#     # ax.set_aspect('equal')

# plt.tight_layout()
# plt.suptitle("1:1 Plots of DEM vs Conductivity", fontsize=14, y=1.02)
# plt.show()


# fig.savefig(rootPath / f'figures/{project}_EM_ECa_DEM_11.png', dpi=300)



