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
from geoutils import uEM, uGridOp, uTIR

#%%
plt.close('all')
rootPath = Path('.')
rawDir = rootPath / 'raw/EM6L/'
targetProjection='EPSG:32629'
project = 'MULTIWATER' # Secca MULTIWATER Sinnika
EM_prepro_file_Majadas = 'MAJ_SM_merged' # MAJ_SM_merged MAJSM1 MAJ_Secca_merged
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

gdf_Majadas_selec, window, resolution = MajUtils.get_project_settings(project, rootPath)   

    
#%%
logEM_Majadas = pd.read_csv(rootPath/'raw/log_EM_Majadas.csv',
                           sep=';'
                           )
logEM_Majadas.columns
#%% Load the DEM GeoTIFF
dem = rxr.open_rasterio(rootPath/'shapefiles/MDT02-ETRS89-HU30-0624-1-COB2.tif', masked=True)

# If it's a single band (typical for DEM), drop the band dimension
if "band" in dem.dims and dem.sizes["band"] == 1:
    dem = dem.squeeze("band", drop=True)

dem = dem.rio.reproject(targetProjection)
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

k.convertFromCoord(
                    targetProjection='EPSG:32629'
                    )

k.surveys[0].df.columns
k.rollingMean(window=4)
k.filterPercentile(qmin=1, qmax=99)

fig, ax = plt.subplots()
k.showMap(
    coil=col2plot[0],
    contour=False,
    pts=True,
    ax=ax,
)

k.driftCorrection(radius=2,apply=True)


#%%
k.surveys[0].df.columns
coil = col2plot[4]
fig, ax = plt.subplots()
da = uGridOp.rasterize_df(k.surveys[0].df,
                           resolution=30, 
                           method='linear', 
                           crs=targetProjection,
                           value_col=coil
                           )
# da.rio.to_raster("HCP0_20_10m.tif")  # save as GeoTIFF
da.plot(ax=ax)  # quick visualization with xarray/matplotlib
gdf_Majadas_selec.plot(ax=ax, 
                        edgecolor='red',
                        facecolor='none'
                        )

#%%

# resolutions = [10, 30, 100]
resolutions = [2.5, 5, 10]
selected_cols = [col2plot[i] for i in [1, 3, 5]]

for i, col in enumerate(selected_cols):
    fig, axes = plt.subplots(1, 3, 
                             figsize=(15, 5), 
                             constrained_layout=True)

    plots = []
    for j, res in enumerate(resolutions):
        ax = axes[j]

        da = uGridOp.rasterize_df(k.surveys[0].df, value_col=coil,
                                   resolution=res, 
                                   method='linear', 
                                   crs=targetProjection
                                   )

        # da = uGridOp.bin_points_to_ds_grid(k.surveys[0].df, 
        #                                col=col, 
        #                                 resolution=res,
        #                                 crs=targetProjection
        #                                  )
        # uGridOp.bin_ds_to_3d_grid(da['HCP0.33'])
        
        # Plot with colorbar suppressed
        im = da.plot(ax=ax, cmap='viridis', 
                     add_colorbar=False,
                     # opacity= da.alpha
                     )
        plots.append(im) 

        gdf_Majadas_selec.plot(ax=ax, 
                               edgecolor='red',
                               facecolor='none',
                               linewidth=1)
        ax.set_title(f"{col} @ {res} m")

        ax.plot(k.surveys[0].df.x,k.surveys[0].df.y,
                )
    # Create a colorbar from the first plot
    cbar = fig.colorbar(plots[0], ax=axes, orientation='vertical', fraction=0.02, pad=0.02)
    cbar.set_label('Apparent Conductivity (mS/m)', fontsize=10)

    fig.suptitle(f"EM Conductivity Map: {col}", fontsize=14)
    fig.savefig(rootPath / f'{figPath}/{project}_EM_ECa_map_{col}.png', dpi=300)
    plt.show()
    plt.close(fig)



