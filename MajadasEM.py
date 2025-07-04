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
import Agramon_utils as AgUtils
from shapely.geometry import Point
import geopandas as gpd
import seaborn as sns

#%%
rootPath = Path('/home/ben/Nextcloud/BenCSIC/Codes/tech4agro/Agramon_geophy/')
figPath = rootPath/ 'figures'
preproDir = rootPath / 'prepro'
rawDir = rootPath / 'raw/EM6L/'

plot_names = [
    # "Plot1PostFirefascine", 
    "Plot2PostFirefascine", "Plot3PostFirefascine",
    "Plot4Mulching", "Plot5Mulching", "Plot6Control",
    "Plot7Mulching", "Plot8Mulching", "Plot9Control", 
    # "Plot10Control"
]

dtm_dataset = AgUtils.load_dtm_stack(rootPath, plot_names)
gdf_Agramon = AgUtils.load_plot_shapefiles(plot_names,rootPath/'shapefiles')

fig, ax = plt.subplots(figsize=(10, 8))
gdf_Agramon.plot(ax=ax, column="PlotID", legend=True, edgecolor="black", alpha=0.5)
ax.set_title("All Plot Boundaries")
plt.show()


#%%
# gdf_points = generate_random_points(gdf_Agramon, 1e3)  # generate 100 points
# gdf_measurements = AgUtils.generate_measurement_geodataframe(gdf_Agramon, 1000)

fig, axs = plt.subplots(3, 2, figsize=(12, 12))
axs = axs.flatten()
for i in range(len(axs)):
    gdf_Agramon.plot(ax=axs[i], edgecolor="black", facecolor="none", linewidth=1)
# AgUtils.plot_conductivity_sensors(gdf_measurements, axs)

plt.tight_layout()
plt.show()


#%%
import pandas as pd

logEM_Agramon = pd.read_csv(rootPath/'raw/log_EM_Agramon_test.csv',
                           sep=';'
                           )
logEM_Agramon.columns

#%% Preprocessing
plt.close('all')
file2plot= [
            # '05FLO1',
            '02AG2',
            'AG3', 
            ]

# Read and append into one DataFrame
df_all = pd.concat(
    [pd.read_csv(f'{rawDir}/{fname}.DAT',sep='\t',) for fname in file2plot],
    ignore_index=True
)
# EM_prepro_file_Agramon = 'combine_Agramon_EM.DAT' 
EM_prepro_file_Agramon = '02AG2.DAT' 
df_all.to_csv(f'{rawDir}/{EM_prepro_file_Agramon}', sep='\t',index=False)
selec_survey = logEM_Agramon[logEM_Agramon['Filename'] == {EM_prepro_file_Agramon}]
CLH = 0
MODE = 'High'

#%%
k = Problem() # this create the main object
k.importGF(
            fnameHi=f'{rawDir}/{EM_prepro_file_Agramon}', #
            device='CMD Mini-Explorer 6L',
            hx=CLH, 
            # calib=selec_survey['Calib Height'].values[0], 
            calib='Yes', 
            # targetProjection='EPSG:32630'
           )

k.convertFromCoord(
                    targetProjection='EPSG:32630'
                    )


col2plot = ['HCP0.20', 'HCP0.33', 'HCP0.50', 'HCP0.72', 'HCP1.03', 'HCP1.50']

k.surveys[0].df.columns


# k.rollingMean(window=10)
# k.surveys[0].df['x'] = k.surveys[0].df['longitude']
# k.surveys[0].df['y'] = k.surveys[0].df['latitude']

# k.filterRepeated()
# k.filterRange()
# k.filterPercentile(qmin=15, qmax=85)
# k.filterBearing(30,35)

col2plot = ['HCP0.20', 'HCP0.33', 'HCP0.50', 'HCP0.72', 'HCP1.03', 'HCP1.50']

fig, ax = plt.subplots()
k.showMap(
    coil=col2plot[0], 
    contour=False, 
    pts=True,
    ax=ax,
)



fig, ax = plt.subplots()
k.show(ax=ax,
       dist=True
       )
plt.suptitle(f'EM 6L (EM_prepro_file_Agramon) --> Coil Height: {CLH} ; Mode: {MODE}')
fig.savefig(f'{rootPath}/figures/EM_ECa_2d.png', dpi=300)


minx, miny, maxx, maxy = gdf_Agramon.total_bounds   

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7, 5))
axes = axes.flatten()

for i, col in enumerate(col2plot):
    ax = axes[i]
    # Plot background raster (optional: comment out if too slow or repetitive)
    # da.plot.imshow(ax=ax, cmap='gray', add_colorbar=False)
    k.showMap(
        coil=col, 
        contour=False, 
        pts=True,
        ax=ax,
    )
    gdf_Agramon.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=1.5)
    gdf_Agramon
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_title(col, fontsize=10)
    ax.set_axis_off()
plt.suptitle(f'EM 6L (EM_prepro_file_Agramon) --> Coil Height: {CLH} ; Mode: {MODE}')
fig.savefig(f'{rootPath}/figures/EM_ECa_map.png', dpi=300)


#%%

df = k.surveys[0].df.copy()
coils = k.surveys[0].coils

# Create geometry from latitude and longitude
geometry = [Point(xy) for xy in zip(df['x'], df['y'])]

# Create GeoDataFrame
gdf_survey = gpd.GeoDataFrame(df, geometry=geometry, crs=gdf_Agramon.crs)  # WGS84
gdf_survey.columns

# Step 1: Annotate treatment types
gdf_Agramon = AgUtils.assign_treatments(gdf_Agramon)

# Step 2: Spatially join treatments to measurement points
gdf_measurements = AgUtils.spatially_join_treatments(gdf_survey, 
                                                     gdf_Agramon)

# Step 3: Compute stats
stats_df = AgUtils.compute_conductivity_stats(coils,
                                              gdf_measurements)
#%%
dtm_reprojected = dtm_dataset.rio.reproject(gdf_measurements.crs)

gdf_measurements.columns
df_with_elev = AgUtils.extract_dtm_values(dtm_reprojected, gdf_measurements)


#%%
fig, axs = plt.subplots(3, 2, figsize=(12, 12),
                        sharex=True,
                        sharey=True
                        )
axs = axs.flatten()
for i in range(len(axs)):
    gdf_Agramon.plot(ax=axs[i], edgecolor="black", facecolor="none", linewidth=1)
AgUtils.plot_conductivity_sensors(gdf_measurements,coils,axs)
fig.savefig(f'{rootPath}/figures/EM_ECa_DEM_coil0.png', dpi=300)

#%%

fig, axes = plt.subplots(2, 3, figsize=(15, 10),
                         sharex=True,sharey=True)
axes = axes.flatten()
AgUtils.plot_interpolated_conductivity(gdf_measurements, coils, axes,
                                       grid_res=10,
                                       vmin=10,vmax=40
                                       )
for i in range(len(axs)):
    gdf_Agramon.plot(ax=axes[i], edgecolor="black", facecolor="none", linewidth=1)
plt.tight_layout()
fig.savefig(f'{rootPath}/figures/EM_ECa_interp.png', dpi=300)

#%%

fig, ax = plt.subplots(figsize=(8,6))
cax = AgUtils.imshow_cond_by_elevation_treatment(df_with_elev, 
                                   cond_col=coils[0], bins=3,
                                   ax=ax
                                   )
fig.colorbar(cax, label=f"{coils[0]} [mS/m]")
fig.savefig(f'{rootPath}/figures/EM_ECa_DEM_coil0.png', dpi=300)


fig, ax = plt.subplots(figsize=(8,6))
cax = AgUtils.imshow_cond_by_elevation_treatment(df_with_elev, 
                                   cond_col=coils[5], bins=3,
                                   ax=ax
                                   )
fig.colorbar(cax, label=f"{coils[0]} [mS/m]")
fig.savefig(f'{rootPath}/figures/EM_ECa_DEM_coil0.png', dpi=300)

#%%
gdf_measurements.columns
# Melt the DataFrame for easier plotting
melted = gdf_measurements.melt(id_vars='Treatment', 
                               value_vars=coils,
                                var_name='Sensor', 
                                value_name='Conductivity'
                                )

fig, ax = plt.subplots(figsize=(12,6))
sns.boxplot(data=melted, x='Sensor', y='Conductivity', hue='Treatment',
            ax=ax)
plt.title('Conductivity Distribution per Sensor and Treatment')
plt.xticks(rotation=45)
plt.tight_layout()
fig.savefig(f'{rootPath}/figures/EM_ECa_stats_barplot.png', dpi=300)

#%%
import pyvista as pv
import numpy as np
from scipy.interpolate import RegularGridInterpolator

# --- Step 1: Prepare raster grid ---
array_name = "Plot6Control"
da = dtm_reprojected[array_name].fillna(0)

x = dtm_reprojected['x'].values
y = dtm_reprojected['y'].values
z_grid = da.values

# Ensure y is increasing for interpolation
interp_func = RegularGridInterpolator((y[::-1], x), z_grid[::-1, :], bounds_error=False, fill_value=0)

# --- Step 2: Extract point coordinates and interpolate elevation ---
x_pts = gdf_measurements['x'].values
y_pts = gdf_measurements['y'].values
xy_pts = np.column_stack((y_pts, x_pts))  # order: (y, x)

z_pts = interp_func(xy_pts)  # Interpolated elevation

# --- Step 3: Create PyVista point cloud ---
points = np.column_stack((x_pts, y_pts, z_pts))
point_cloud = pv.PolyData(points)
point_cloud["HCP0.50"] = gdf_measurements["HCP0.50"].values

# --- Step 4: Create terrain surface ---
xx, yy = np.meshgrid(x, y)
grid = pv.StructuredGrid(xx, yy, z_grid)

# --- Step 5: Plot ---
plotter = pv.Plotter()
plotter.add_mesh(grid, cmap="terrain", show_edges=False, 
                 # show_bounds=True
                 )
plotter.add_mesh(grid.outline(), color="black", line_width=2)

plotter.add_points(point_cloud, render_points_as_spheres=True, point_size=10,
                   cmap="viridis", scalar_bar_args={"title": "HCP0.50"})

plotter.show()



#%%


# # Group by and calculate mean/std
# grouped = gdf_measurements.groupby('Treatment')[coils].agg(['mean', 'std'])

# # Plot
# fig, ax = plt.subplots(figsize=(10,6))
# sensors = [f'{coils}{i} [mS/m]' for i in range(1, 7)]
# x = np.arange(len(sensors))
# width = 0.25

# for idx, treatment in enumerate(grouped.index):
#     means = grouped.loc[treatment].xs('mean', level=1)
#     stds = grouped.loc[treatment].xs('std', level=1)
#     ax.bar(x + idx*width, means, width=width, yerr=stds, label=treatment, capsize=3)

# ax.set_xticks(x + width)
# ax.set_xticklabels([f'Sensor {i}' for i in range(1, 7)])
# ax.set_ylabel("Conductivity [mS/m]")
# ax.set_title("Mean ± Std of Conductivity per Treatment")
# ax.legend()
# plt.tight_layout()
# plt.show()
# fig.savefig(f'{rootPath}/figures/EM_ECa_stats_treatments.png', dpi=300)






    # fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7, 5))
    # axes = axes.flatten()

    # for i, col in enumerate(col2plot):
    #     ax = axes[i]
        
    #     # Plot background raster (optional: comment out if too slow or repetitive)
    #     da.plot.imshow(ax=ax, cmap='gray', add_colorbar=False)
    
    #     # Plot your data with the specific 'coil'
    #     k.showMap(
    #         coil=col, 
    #         contour=False, 
    #         pts=True,
    #         ax=ax,
    #         vmin=5, 
    #         vmax=18,
    #     )
    
    #     # Overlay shapefile
    #     gdf_25830_Poveda.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=1.5)
    
    #     # Set axis limits
    #     ax.set_xlim(minx, maxx)
    #     ax.set_ylim(miny, maxy)
    
    #     # Title
    #     ax.set_title(col, fontsize=10)
    #     ax.set_axis_off()
    

    
    # plt.suptitle(f'EM 6L ({ff}) --> Coil Height: {CLH} ; Mode: {MODE}')
    # fig.savefig(f'{rootPath}/EM_mini_explorer6L/figures/{ff}_scaled.png', dpi=300)
    
# fig, ax = plt.subplots()
# # k.showMap(ax=ax)
# k.showMap(
#         coil='VCP0.20', 
#           contour=False, 
#           pts=True,
#           ax=ax
#           )
# da.plot.imshow()  # or another suitable colormap
# gdf_25830_Poveda.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=1.5)

# ax.set_xlim(minx, maxx)
# ax.set_ylim(miny, maxy)
# Optional: remove axis
# ax.set_axis_off()
# plt.show()




#