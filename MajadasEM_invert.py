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
import numpy as np
import pyvista as pv

# import geoutils  
from geoutils import uEM, uGridOp
import contextily as ctx


#%%
plt.close('all')
rootPath = Path('.')
invertedDir = rootPath / 'inverted'
rawDir = rootPath / 'raw/EM6L/'
targetProjection='EPSG:32629'
project = 'MULTIWATER' # Secca MULTIWATER Sinnika
EM_prepro_file_Majadas = 'MAJSM1' # MAJ_SM_merged MAJSM1 MAJ_Secca_merged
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

run_inv = False

#%%

gdf_Majadas = gpd.read_file(rootPath/'shapefiles/Tech4Agro_AOIs.geojson')
gdf_Majadas = gdf_Majadas.to_crs(targetProjection)
names = ['multiwater','secca1','secca2']
for i, row in gdf_Majadas.iterrows():     
    single_gdf = gpd.GeoDataFrame([row], crs=gdf_Majadas.crs)
    name = names[i]
    single_gdf.to_file(rootPath / f"shapefiles/{name}.shp")

gdf_Majadas_selec, window_prj, EC_TargetResolution = MajUtils.get_project_settings(project, 
                                                                                   rootPath,
                                                                                   # EC_TargetResolution=5
                                                                                   )   
    
#%%

logEM_Majadas = pd.read_csv(rootPath/'raw/log_EM_Majadas.csv',
                           sep=';'
                           )
logEM_Majadas.columns
maskSecca = logEM_Majadas['Project']=='Secca'
logEM_Majadas[maskSecca]['Filename']

#%%
# Load the DEM GeoTIFF
dem = rxr.open_rasterio(rootPath/'shapefiles/MDT02-ETRS89-HU30-0624-1-COB2.tif', masked=True)
if "band" in dem.dims and dem.sizes["band"] == 1:
    dem = dem.squeeze("band", drop=True)
dem = dem.rio.reproject(targetProjection)

#%%

if gdf_Majadas_selec is not None:
    dem_clipped = dem.rio.clip(gdf_Majadas_selec.geometry, 
                               gdf_Majadas_selec.crs, drop=True)
# dem_clipped.plot.imshow()

#%%
# EM_prepro_file_Majadas = '0506MAJCTE'
selec_survey = logEM_Majadas[logEM_Majadas['Filename'] == EM_prepro_file_Majadas]
CLH = selec_survey['Calib Height']
MODE = selec_survey['Coil config']  
filename = selec_survey['Filename'].values[0]
# filename = '0506MAJCTE'

#%%
k = Problem() # this create the main object
k.importGF(
            fnameHi=f'{preproDir}/{filename}.DAT', #
            device='CMD Mini-Explorer 6L',
            hx=CLH, 
            # calib=selec_survey['Calib Height'].values[0], 
            calib='F-0m',
            # targetProjection=targetProjection
           )


k.convertFromCoord(
                    # targetProjection='EPSG:32630'
                    targetProjection='EPSG:32629'
                    )

# k.convertFromCoord(
#                     targetProjection=targetProjection
#                     )

k.surveys[0].df.columns
len(k.surveys[0].df)
k.surveys[0].df.x


k.rollingMean(window=window_prj)
# k.surveys[0].df['x'] = k.surveys[0].df['longitude']
# k.surveys[0].df['y'] = k.surveys[0].df['latitude']

# k.filterRepeated()
k.filterRange(0,50)
k.filterPercentile(qmin=2, qmax=98)
# k.filterBearing(30,35)
k.show()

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

#%%
fig, ax = plt.subplots()
k.showMap(
    coil=col2plot[0],
    contour=False,
    pts=True,
    ax=ax,
)

if gdf_Majadas_selec is not None:
    gdf_Majadas_selec.plot(ax=ax, edgecolor="red", facecolor="none", linewidth=1)
    # Set xlim and ylim from the GeoDataFrame bounds
    xmin, ymin, xmax, ymax = gdf_Majadas_selec.total_bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

ctx.add_basemap(ax, 
                crs='EPSG:32629', 
                source=ctx.providers.Esri.WorldImagery,
                alpha=0.4
                )
plt.tight_layout()
plt.show()

#%%
k.crossOverPointsError()


#%% Prepare inversion
scenario_name = 'fixed_conds_with_bounds'
scenarios = {
        "no_fixed_conds_5layers": {
            "conds0": np.array([5, 10, 15, 20, 25]),       # 5 conductivity values
            "depths0": np.array([0.1, 0.5, 1, 2]),         # 4 depth breakpoints
            "fixedDepths": [False] * 4,                    # One per depth
            "fixedConds": [False] * 5,                      # One per conductivity 
            "bnds":None

        },
    "no_fixed_conds": {
        "conds0": np.array([5, 40, 40]),
        "depths0": np.array([0.1, 1]),
        "fixedDepths": [False, False],
        "fixedConds": [False, False, False],
        "bnds":None

    },
    "with_fixed_cond_5layers": {
    "conds0": np.array([0.1, 10, 15, 20, 25]),       # 5 conductivity values
    "depths0": np.array([0.1, 0.5, 1, 2]),         # 4 depth breakpoints
    "fixedDepths": [False] * 4,                    # Allow all depths to vary
    "fixedConds": [True, False, False, False, True],  # Fix top and bottom conductivities
        "bnds":None

    },
    "with_fixed_cond": {
        "conds0": np.array([0.1, 10, 40]),
        "depths0": np.array([0.1, 1]),
        "fixedDepths": [False, False],
        "fixedConds": [True, False, False],
        "bnds":None
    },
 "no_fixed_conds_with_bounds": {
        "conds0": np.array([5, 5, 5]),
        "depths0": np.array([0.1, 1]),
        "fixedDepths": [True, False],
        "fixedConds": [False, False, False],
        # "bnds":None
        "bnds": [
            # (0, 0.1),   # bounds for depth1
            (0.11, 3),      # bounds for depth2
            (1, 100),       # EC layer1
            (1, 100),      # EC layer2
            (1, 100)       # EC layer3
        ]
    },
 "fixed_conds_with_bounds": {
        "conds0": np.array([5, 5, 5]),
        "depths0": np.array([0.1, 1]),
        "fixedDepths": [True, True],
        "fixedConds": [False, False, False],
        "bnds": [
            # (0.05, 0.5),   # bounds for depth1
            # (0.5, 3),      # bounds for depth2
            (1, 100),       # EC layer1
            (1, 100),      # EC layer2
            (1, 100)       # EC layer3
        ]
    }
 }


selected = scenarios[scenario_name]

init_args = {k: v for k, v in selected.items() if k != 'bnds'}
k.setInit(**init_args)
timings = {}

# Define the combinations you want to test
config =  {

    # 'forwardModel': 'CS', 
    #  'method':  'MCMC', 
    #  'regularization': 'l2', 
    #  'alpha': 0.07, 
    #  'beta': 0.5, 
    #  'label': 'CS-MCMC-L2',
    # 'threed': True
    #   }
   
    'forwardModel': 'CS', 
     'method':  'GPS', 
     'regularization': 'l2', 
     'alpha': 0.07, 
     'beta': 0.5, 
     'label': 'CS-GPS-L2',
    'threed': True
      }

   # 'forwardModel': 'FSlin', 
   #   'method':  'L-BFGS-B', #'L-BFGS-B',
   #   'regularization': 'l2', 
   #   'alpha': 0.07, 
   #   'beta': 0.1, 
   #   'label': 'CS-L-BFGS-B-L2',
   #   'threed': True
   #   }
   # 'forwardModel': 'CS', 
   #   'method':  'L-BFGS-B', #'L-BFGS-B',
   #   'regularization': 'l2', 
   #   'alpha': 0.07, 
   #   'beta': 0.1, 
   #   'label': 'CS-L-BFGS-B-L2',
   #   'threed': True
   #   }

#%% Study a sample before inerting all points

import copy
k_sample = copy.deepcopy(k)       # shallow copy
k_sample.surveys[0].df = k_sample.surveys[0].df[0:200]

k_sample.show()

k_sample.setInit(**init_args)

k_sample.invert(
    forwardModel=config['forwardModel'],
    method=config['method'],
    regularization=config['regularization'],
    alpha=config['alpha'],
    beta=config['beta'],
    bnds=selected['bnds'],
    njobs=-1
)
# k_sample.showResults()
k_sample.computeDOI(nlayers=len(selected['conds0']))
DOI = np.mean(k_sample.dois)

# Save DOI to text file
doi_txt_path = figPath / f"DOI_11_{scenario_name}_{config['label']}.txt"
with open(doi_txt_path, 'w') as f:
    f.write(f"DOI (mean): {DOI:.4f}\n")


# Plot and save figure
fig, ax = plt.subplots()
k_sample.showOne2one(ax=ax)
fig.savefig(figPath / f"Sample_11_{scenario_name}_{config['label']}.png")
plt.close(fig)  # Close figure to save memory

# Plot and save figure
fig, ax = plt.subplots()
k_sample.showResults(ax=ax)
fig.savefig(figPath / f"Sample_{scenario_name}_{config['label']}.png")
plt.close(fig)  # Close figure to save memory
# k_sample.surveys[0].df.x

#%%

new_savename = f"{invertedDir}/inv_{config['label']}_{scenario_name}_{project}_EM"
    
if run_inv == True:
    k.lcurve()
    # alpha = 0.13 # based on observation of the L-curve (vertical smoothing)
    
    # for cfg in configs:
    k.invert(
        forwardModel=config['forwardModel'],
        method=config['method'],
        regularization=config['regularization'],
        alpha=config['alpha'],
        beta=config['beta'],
        bnds=selected['bnds'],
        njobs=-1,
        annplot=True,
        threed=config['threed'],
    )
    mean_misfit = np.mean(k.misfits[0])
    timings[config['label']] = [mean_misfit]
    
    # Plot and save figure
    fig, ax = plt.subplots()
    k.showOne2one(ax=ax)
    fig.savefig(figPath / f"{config['label']}.png")
    plt.close(fig)  # Close figure to save memory
    
    summary_path = invertedDir / "timings_RMSE_Inversion_summary.txt"
    with open(summary_path, "w") as f:
        for key, (misfit) in timings.items():
            line = f"{key:15s}: RRMSE {misfit[0]:.2f} %"
            print(line)
            f.write(line + "\n")
    
    k.saveInvData(invertedDir)
    # k.saveInvData('.')
    old_name = os.path.join(str(invertedDir), 'inv_' + filename + '.csv')
    # Rename if the old file exists and the new one doesn't yet
    if os.path.exists(os.path.join(str(invertedDir), 'inv_' + filename + '.csv')):
        os.rename(old_name, new_savename + '.csv')
        print(f"Renamed: {old_name} → {new_savename}")
    else:
        print("No renaming needed or file already exists.")
    
else:
    k = Problem() # this create the main object
    k.importModel(new_savename + '.csv')
    df_tmp = pd.read_csv(new_savename + '.csv')
    # k.surveys[0].df[['x','y']] = df_tmp[['x','y']]

    fig, ax = plt.subplots()
    k.showResults(ax=ax)
    fig.savefig(f'{figPath}/EM_EC_2d.png', dpi=300)
    k.convertFromCoord(
                        # targetProjection='EPSG:32630'
                        targetProjection='EPSG:32629'
                        )
    
#%%
depths = k.depths[0]
sig = k.models[0]
try:
    xy = k.surveys[0].df[['x','y']].values
except:
    xy = df_tmp[['x','y']].values    

#%%
# Assuming self.models, self.depths, index, ipos are defined
fig, ax = plt.subplots()
uEM.plot_ECprofile_stats(k_sample.models, 
                           k_sample.depths,
                           index=0, 
                           ipos=np.arange(0,200,1),
                           ax=ax,
                           )
output_path = figPath / f"2dmodel_stats_sample{config['label']}_{scenario_name}.png"
fig.savefig(output_path, dpi=300)

fig, ax = plt.subplots()
uEM.plot_ECprofile_stats(k.models, 
                           k.depths,
                           index=0, 
                           ipos=np.arange(0,len(k.models[0]),1),
                           ax=ax,
                           )
output_path = figPath / f"2dmodel_stats_{config['label']}_{scenario_name}.png"
fig.savefig(output_path, dpi=300)

#%%
# Plot and save figure
fig, ax = plt.subplots()
# k_sample.showOne2one(ax=ax)
k_sample.showMisfit(ax=ax)
fig.savefig(figPath / f"Misfit_sample_{config['label']}_{scenario_name}.png", dpi=300)


fig, ax = plt.subplots()
k_sample.show(ax=ax,
       dist=True
       )
plt.suptitle(f'EM 6L --> Coil Height: {CLH} ; Mode: {MODE}')
fig.savefig(figPath / f"sample_EM_ECa_2d_{config['label']}_{scenario_name}.png", dpi=300)


#%%
 
crs = targetProjection
ds = uEM.build_ds_from_EClayers(depths, 
                                sig,
                                xy, 
                                crs,
                                )

ds_sel = ds.isel(point=slice(0, 15))

# Extract min/max values for colormap scaling
vmin = ds_sel['EC'].min()
vmax = ds_sel['EC'].max()

#%%
Depths_binned = uGridOp.bin_ds_to_3d_grid(ds, 
                             var='depth_bottom', 
                             pixel_size=EC_TargetResolution, 
                             )

#%%
EC_binned = uGridOp.bin_ds_to_3d_grid(ds, 
                                     var='EC', 
                                     pixel_size=EC_TargetResolution, 
                                     # dz=5
                                     )

# EC_binned_std = uGridOp.bin_ds_to_3d_grid(ds, 
#                                      var='EC_std', 
#                                      pixel_size=EC_TargetResolution, 
#                                      # dz=5
#                                      )

#%%
pl = pv.Plotter(window_size=[5000, 5000],off_screen=True)
uEM.plot_dsEC_layers_pyvista(ds_sel, 
                               var='EC',
                               max_depth=DOI,
                               vmin=0,vmax=73,
                               plotter=pl
                               )
pl.show_grid()
pl.add_scalar_bar(title='value')
pl.show()
pl.screenshot(figPath/'pv_EC.png')
pl.close()
# ds_sel.rio.crs

#%%
# EC_binned = EC_binned.rio.write

EC_binned.to_netcdf(f"{invertedDir}/EC_binned_3d_RES_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.nc")
EC_binned = EC_binned.rio.write_crs(targetProjection)
Depths_binned.rio.write_crs(targetProjection,inplace=True)
Depths_binned.rio.crs

for li in range(len(EC_binned.layer)):
    out_path = os.path.join(
        invertedDir,
        f"Layer_{li}_EC_binned_3d_RES_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.tif"
    )
    da = EC_binned['EC_binned3d'].isel(layer=li)  # extract only one 2D array
    da = da.drop_vars(['layer']) if 'layer' in da.coords else da  # remove extra coords
    da.rio.to_raster(out_path)


for li in range(len(Depths_binned.layer)):
    out_path = os.path.join(
        invertedDir,
        f"Depths_{li}_3d_RES_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.tif"
    )
    da = Depths_binned['depth_bottom_binned3d'].isel(layer=li)
    da = da.drop_vars(['layer']) if 'layer' in da.coords else da
    da.rio.to_raster(out_path)

    
#%%
# fig, ax = plt.subplots()

fig, axs, im = uEM.plot_3d_layers(
    ds=Depths_binned,
    variable_name='depth_bottom_binned3d',
    # vmin=0, vmax=5,
    cmap='viridis',
    figPath=None,
    label='EC (mS/m)',
    gdf=gdf_Majadas_selec,
    colorbar=False
)

fig.tight_layout(rect=[0, 0.1, 0.9, 1])  # leave room for external cbar

# Add shared colorbar outside
cbar_ax = fig.add_axes([1.01, 0.25, 0.02, 0.5])  # [left, bottom, width, height]
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label("depth bottom (mS/m)")
plt.tight_layout()
fig.savefig(figPath / f"depth_layers_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.png", 
            dpi=300, bbox_inches='tight')

#%%

fig, ax = plt.subplots()
gdf_Majadas_selec.plot(ax=ax, edgecolor="red", facecolor="none", linewidth=1)
ctx.add_basemap(ax, 
                crs=EC_binned.rio.crs, 
                source=ctx.providers.Esri.WorldImagery,
                alpha=0.9
                )

#%%


fig, axs, im = uEM.plot_3d_layers(
    ds=EC_binned,
    variable_name='EC_binned3d',
    vmin=0, vmax=40,
    cmap='viridis_r',
    figPath=None,
    label='EC (mS/m)',
    gdf=gdf_Majadas_selec,
    colorbar=False
)

ctx.add_basemap(axs[1], 
                crs=EC_binned.rio.crs, 
                source=ctx.providers.Esri.WorldImagery,
                alpha=0.4
                )
# ctx.add_basemap(axs[1], 
#                 crs=EC_binned.rio.crs, 
#                 source=ctx.providers.Esri.WorldImagery,
#                 alpha=0.2
#                 )
# fig.tight_layout(rect=[0, 0.1, 0.9, 1])  # leave room for external cbar

# Add shared colorbar outside
cbar_ax = fig.add_axes([1.01, 0.25, 0.02, 0.5])  # [left, bottom, width, height]
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label("EC (mS/m)")
plt.tight_layout()
fig.savefig(figPath / f"EC_layers_scaled_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.png", 
            dpi=300, bbox_inches='tight')

#%%
fig, axs, im = uEM.plot_3d_layers(
    ds=EC_binned,
    variable_name='EC_binned3d',
    cmap='viridis_r',
    figPath=None,
    label='EC (mS/m)',
    gdf=gdf_Majadas_selec,
    colorbar=True
)

plt.tight_layout()
fig.savefig(figPath / f"EC_layers_{EC_TargetResolution}_o_{config['label']}_{scenario_name}.png", 
            dpi=300, bbox_inches='tight')

#%%

# EC_binned.isel(z=i)['alpha_mask'].plot.imshow()
