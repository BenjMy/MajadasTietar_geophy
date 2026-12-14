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
from geoutils import uEM, uGridOp

#%%
plt.close('all')
rootPath = Path('.')
rawDir = rootPath / 'raw/EM6L/'
targetProjection='EPSG:32629'
project = 'Secca' # Secca MULTIWATER Sinnika_Low Sinnika_Hi RyC
EM_prepro_file_Majadas = 'MAJ_Secca_merged' # MAJ3TREE MAJ_SM_merged MAJSM1 MAJ_Secca_merged SINEA2 0103MAJ MAJ3 MAJ4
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

gdf_Majadas_selec, window, resolution = MajUtils.get_project_settings(project, rootPath)   

# resolution = 2
#%%

gdf_Majadas = gpd.read_file(rootPath/'shapefiles/Tech4Agro_AOIs.geojson')
gdf_Majadas = gdf_Majadas.to_crs(targetProjection)
names = ['multiwater','secca1','secca2']
for i, row in gdf_Majadas.iterrows():     
    single_gdf = gpd.GeoDataFrame([row], crs=gdf_Majadas.crs)
    name = names[i]
    single_gdf.to_file(rootPath / f"shapefiles/{name}.shp")
    

if project == 'Secca':
    # gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/secca2.shp')
    gdf_Majadas_selec = None
elif project == 'MULTIWATER':
    gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/multiwater.shp')
elif project == 'Sinnika':
    gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/secca2.shp')
else:
    gdf_Majadas_selec = None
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

#%%
if gdf_Majadas_selec is not None:
    dem_clipped = dem.rio.clip(gdf_Majadas_selec.geometry, 
                               gdf_Majadas_selec.crs, drop=True)
else:
    dem_clipped=dem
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
#%%

df_inphase = pd.read_csv(f'{preproDir}/{filename}.DAT',sep='\t')
df_inphase.columns

colname_inph = [f'Inph.{i+1} [ppt]' for i in range(6)]
df_inphase[colname_inph]

for c in k.surveys[0].df.columns:
    df_inphase[c] = k.surveys[0].df[c]


#%%
k.surveys[0].df.columns
# k.rollingMean(window=4)
# k.surveys[0].df['x'] = k.surveys[0].df['longitude']
# k.surveys[0].df['y'] = k.surveys[0].df['latitude']

# k.filterRepeated()
# k.filterPercentile(qmin=1, qmax=99)
# k.filterBearing(30,35)

col2plot_inph = [cl + '_inph' for cl in col2plot]
k.show(coil=col2plot)
k.filterRange(0,50)

k.show(coil=col2plot_inph)
# k.filterPercentile(coil=col2plot_inph, qmin=10, qmax=90)
# k.filterPercentile(qmin=1, qmax=5)
k.show(coil=col2plot_inph)
# k.show(coil=col2plot)

# k.crossOverPointsDrift()
# k.driftCorrection(radius=2,apply=True,coils=col2plot_inph)
# k.driftCorrection(radius=2,apply=False)
# k.crossOverPointsError()

# k.surveys[0].df.to_csv(f'{preproDir}/corDrift_{filename}.DAT',sep='\t', index=False)


#%%

# Data setup
df_ECa = k.surveys[0].df  # DataFrame with 'x', 'y' and coil columns (e.g. col2plot)

#%%

# Create a copy to store results
df_inph_processed = pd.DataFrame(index=df_inphase.index)

for col in colname_inph:  # or any subset
    # Compute percentiles
    vmin, vmax = np.percentile(df_inphase[col], [5, 90])
    valid_mask = (df_inphase[col] >= vmin) & (df_inphase[col] <= vmax)
    filtered_series = df_inphase[col].where(valid_mask)
    smoothed_series = filtered_series.rolling(window=1,
                                              center=True,
                                              min_periods=1).mean()
    
    # Store results
    df_inph_processed[f'{col}'] = smoothed_series

df_inph_processed['x'] = df_ECa['x']
df_inph_processed['y'] = df_ECa['y']

# df.plot(y=col2plot[0])
fig, ax = plt.subplots()
# Plot each column on the same axis
df_inph_processed[colname_inph].plot(ax=ax)
ax.set_title("In-phase Signals")
ax.set_xlabel("Index or Time")
ax.set_ylabel("In-phase [ppt]")
ax.legend(title="Channels", loc='upper right')  # Automatically shows all
ax.grid(True)
plt.tight_layout()
plt.show()

#%%

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Define coil index
coil_idx = 5
eca_col = col2plot[coil_idx]
inph_col = f'{colname_inph[coil_idx]}'  # or colname_inph[coil_idx]

# Find common coordinates (x, y) between both DataFrames
coords_eca = df_ECa[['x', 'y']]
coords_inph = df_inph_processed[['x', 'y']]

# Merge on x and y to keep only common points
common_coords = pd.merge(coords_eca, coords_inph, on=['x', 'y'])

# Filter both dataframes to common coords by merging again (to keep all columns)
df_eca_common = pd.merge(df_ECa, common_coords, on=['x', 'y'])
df_inph_common = pd.merge(df_inph_processed, common_coords, on=['x', 'y'])

# Now plot using aligned coordinates and data
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))

# Plot ECa
sc0 = axes[0].scatter(
    df_eca_common['x'], df_eca_common['y'],
    c=df_eca_common[eca_col],
    cmap='viridis',
    s=10,
    edgecolor='none'
)
axes[0].set_title(f'Aligned ECa - {eca_col}')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
plt.colorbar(sc0, ax=axes[0], label='ECa')

# Plot In-phase
sc1 = axes[1].scatter(
    df_inph_common['x'], df_inph_common['y'],
    c=df_inph_common[inph_col],
    cmap='plasma',
    s=10,
    edgecolor='none'
)
axes[1].set_title(f'Aligned In-phase - {inph_col}')
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')
plt.colorbar(sc1, ax=axes[1], label='In-phase')
axes[0].set_aspect('equal', adjustable='box')
axes[1].set_aspect('equal', adjustable='box')

plt.suptitle(f'EM 6L Coil Height: {CLH} ; Mode: {MODE}')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig(f'{rootPath}/figures/{project}_Aligned_ECa_InPhase_maps.png', dpi=300)
plt.show()

#%%

coil = col2plot[4]
fig, ax = plt.subplots()
da = uGridOp.rasterize_df(df_inph_common, value_col=inph_col,
                           resolution=resolution, 
                           method='linear', 
                           crs=targetProjection
                           )
# da.rio.to_raster("HCP0_20_10m.tif")  # save as GeoTIFF
da.plot(ax=ax)  # quick visualization with xarray/matplotlib
ax.set_aspect('equal', adjustable='box')
#%%

da_ECa = uGridOp.bin_points_to_ds_grid(df_ECa, col=eca_col, 
                                   resolution=resolution,
                                   crs='EPSG:32629'
                                 )
da_inph = uGridOp.bin_points_to_ds_grid(df_inph_common, col=inph_col, 
                                   resolution=resolution,
                                   crs='EPSG:32629'
                                 )


fig, axes = plt.subplots(1, 2, figsize=(12, 6))  # 1 row, 2 columns

# Plot da_ECa on the first subplot
da_ECa.plot(ax=axes[0], cmap='viridis', add_colorbar=True)
axes[0].set_title('da_ECa')
axes[0].set_aspect('equal', adjustable='box')

# Plot da_inph on the second subplot
da_inph.plot(ax=axes[1], cmap='viridis', add_colorbar=True)
axes[1].scatter(
    df_inph_common['x'], df_inph_common['y'],
    c='k', s=0.1, edgecolor='none'
)
axes[1].set_title('da_inph with scatter')
axes[1].set_aspect('equal', adjustable='box')

plt.tight_layout()
plt.show()

#%%
labels = ['ECa','Inphase']
for i, dvar in enumerate([da_ECa,da_inph]):

    if dvar.rio.crs != dem_clipped.rio.crs:
        dvar = dvar.rio.reproject(dem_clipped.rio.crs)
    
    dem_masked_matched = dem_clipped.rio.reproject_match(dvar).where(~dvar.isnull())
    
    assert dem_masked_matched.shape == dvar.shape, "¡Las dimensiones no coinciden!"
    
    # Obtener límites espaciales del raster sin preocuparte por NaNs
    xmin, ymin, xmax, ymax = dem_masked_matched.rio.bounds()
    
    # Crear figura con subplots
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(14, 6))
    
    # Plot DEM
    dem_masked_matched.plot(ax=axes[0], cmap='terrain', cbar_kwargs={'label': 'Elevation (m)'})
    axes[0].set_title("DEM")
    
    # Plot ECa
    dvar.plot(ax=axes[1], cmap='viridis', cbar_kwargs={'label': labels[i]})
    axes[1].set_title(labels[i])
    
    # Aplicar límites
    for ax in axes:
        ax.set_xlim([xmin, xmax])
        ax.set_ylim([ymin, ymax])
        ax.set_aspect('equal')  # o 'equal', 'box'
    
    
    plt.tight_layout()
    plt.show()

#%%
uEM.scatter_1to1_with_r2(dem_masked_matched.values, da_ECa.values,
                     xlabel="Elevation (m)",
                     ylabel="Apparent Conductivity (ECa)",
                     title="1:1 Scatter Plot - DEM vs ECa")

uEM.scatter_1to1_with_r2(dem_masked_matched.values, da_inph.values,
                     xlabel="Elevation (m)",
                     ylabel="InPH",
                     title="1:1 Scatter Plot - DEM vs InPH")



#%%

twi_path = preproDir / 'twi.tif'
twi_da = rxr.open_rasterio(twi_path)

if da_ECa.rio.crs != twi_da.rio.crs:
    twi_da = twi_da.rio.reproject(da_ECa.rio.crs)
twi_masked_matched = twi_da.rio.reproject_match(da_ECa)

assert dem_masked_matched.shape == da_ECa_masked.shape, "¡Las dimensiones no coinciden!"

# twi_da = twi_da.rio.clip(gdf_Majadas_selec.geometry, 
#                         crs=gdf_Majadas_selec.crs)

# Crear figura con subplots
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(14, 6))

# Plot DEM
twi_masked_matched.plot(ax=axes[0], cmap='terrain', cbar_kwargs={'label': 'TWI'})
axes[0].set_title("TWI")

# Plot ECa
da_ECa_masked.plot(ax=axes[1], cmap='viridis', cbar_kwargs={'label': 'ECa'})
axes[1].set_title("da_ECa")


# Normalize TWI to [0, 1] range
twi_da_norm = (twi_da - twi_da.min()) / (twi_da.max() - twi_da.min())

uEM.scatter_1to1_with_r2(twi_masked_matched.values, da_ECa_masked.values,
                     xlabel="TWI",
                     ylabel="Apparent Conductivity (ECa)",
                     title="1:1 Scatter Plot - DEM vs ECa")

uEM.scatter_1to1_with_r2(twi_masked_matched.values, da_inph_masked.values,
                     xlabel="TWI",
                     ylabel="InPH",
                     title="1:1 Scatter Plot - DEM vs InPH")

#%%
uEM.scatter_1to1_with_r2(dem_masked_matched.values, twi_masked_matched.values,
                     xlabel="Elevation (m)",
                     ylabel="TWI",
                     title="1:1 Scatter Plot - DEM vs TWI")

