import os
from pathlib import Path
import rioxarray as rxr
import matplotlib.pyplot as plt
from whitebox.whitebox_tools import WhiteboxTools
import seaborn as sns
import matplotlib.patches as mpatches
# Use a colormap or qualitative palette for distinct colors
import matplotlib.cm as cm
import numpy as np
from geoutils import uEM, uGridOp
import Majadas_utils as MajUtils
import geopandas as gpd

#%%
plt.close('all')
rootPath = Path('.').resolve()  # ensures absolute path
whiteboxPath = Path('../../WhiteboxTools_linux_amd64/').resolve()  # ensures absolute path
invertedDir = rootPath / 'inverted'
rawDir = rootPath / 'raw/EM6L/'
targetProjection='EPSG:32629'
project = 'MULTIWATER' # Secca MULTIWATER Sinnika
EM_prepro_file_Majadas = 'MAJ_Secca_merged' # MAJ_SM_merged MAJSM1 MAJ_Secca_merged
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

gdf_Majadas_selec, window_prj, EC_TargetResolution = MajUtils.get_project_settings(project, 
                                                                                   rootPath,
                                                                                   # EC_TargetResolution=5
                                                                                   )   
#%%

# Instantiate the tool
wbt = WhiteboxTools()

# Path to the directory containing the whitebox_tools binary
wbt_binary_dir = whiteboxPath / 'WBT'

# Check if the directory exists
if not wbt_binary_dir.exists():
    raise FileNotFoundError(f"'WBT' directory not found at: {wbt_binary_dir}")

# Set the WhiteboxTools directory (where the binary is)
wbt.set_whitebox_dir(str(wbt_binary_dir))  # optional, only if binary not in PATH
wbt.set_working_dir(str(rootPath))  # set working directory
wbt.verbose = True

#%%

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

# dem_clipped = dem.rio.clip(gdf_Majadas_selec.geometry, 
#                            gdf_Majadas_selec.crs, drop=True)



# # Step 4: Crop to extent
# # Make sure CRS match between raster and vector
# if gdf_Majadas_selec.crs != dem_clipped.rio.crs:
#     gdf_Majadas_selec = gdf_Majadas_selec.to_crs(dem_clipped.rio.crs)

# # Crop raster by the geometry of the GeoDataFrame (clip)
# dtm_dataset_cropped = dem_clipped.rio.clip(gdf_Majadas_selec.geometry, 
#                                            crs=gdf_Majadas_selec.crs)

# resolution = np.round(dem_clipped.rio.resolution()[0],2)
# resolutionTitle = f"DTM (Res: {dem_clipped.rio.resolution()[0]:.2f} × {abs(dem_clipped.rio.resolution()[1]):.2f}m)"

# # Plot
fig, ax = plt.subplots(figsize=(10, 8))
dem.plot(ax=ax, cmap='terrain')
gdf_Majadas_selec.plot(ax=ax, 
                       legend=True,
                       edgecolor="red", 
                       # alpha=0.5
                       )
gdf_Majadas_selec.crs
dem.rio.crs

# # Set title using resolution info
# ax.set_title(resolutionTitle)
# ax.set_xlabel("Easting")
# ax.set_ylabel("Northing")

# plt.tight_layout()
# plt.show()


# dtm_dataset_cropped.rio.to_raster(preproDir / 'dem_cropped.tif')
# fig.savefig(figPath/f'Majadas_DEM_{project}_res_{resolution}.png')

dem.rio.to_raster(preproDir / 'dem.tif')


#%%
# File paths for DEM processing and terrain analysis outputs

dem_path = preproDir / 'dem.tif'  
# Cropped Digital Elevation Model (DEM) file
# This is the original DEM clipped to your area of interest.

dem_clean = preproDir / 'dem_with_nodata.tif'  
# Cleaned DEM file with nodata values properly set
# This file has NaNs or invalid pixels handled (e.g., set to nodata) 
# so WhiteboxTools can process it correctly.

filled_dem = preproDir / 'filled_dem.tif'  
# DEM after filling depressions/sinks
# Removes spurious sinks to ensure proper flow routing in hydrological analysis.

slope = preproDir / 'slope.tif'  
# Slope raster computed from the filled DEM
# Slope is usually in degrees or radians and used for many terrain and hydrological calculations.

flow_accum = preproDir / 'flow_accum.tif'  
# Flow accumulation raster based on filled DEM
# Represents the number of upstream cells draining into each cell, key for watershed delineation.

twi = preproDir / 'twi.tif'  
# Topographic Wetness Index raster
# Combines slope and flow accumulation to estimate potential soil moisture or wetness.

triMag = preproDir / 'tri_mag.tif'  
# Topographic Roughness Index raster
# Measures terrain ruggedness, indicating how rough or smooth the terrain is.
triScale = preproDir / 'tri_mag.tif'  

tri = preproDir / 'tri.tif'  

# Output file
ls_output = preproDir / "ls_factor.tif"


#%%

# Step 0: Ensure proper nodata handling in the DEM
print("Preparing DEM for WhiteboxTools...")

dem_da = rxr.open_rasterio(dem_path, masked=True).squeeze()
nodata_val = -9999
dem_da_clean = dem_da.fillna(nodata_val)
dem_da_clean.rio.write_nodata(nodata_val, inplace=True)
dem_da_clean.rio.to_raster(rootPath / dem_clean)


# dem_da.plot()



# Step 1: Fill depressions
print("Filling depressions...")
wbt.fill_depressions(dem_clean, filled_dem)

# Step 2: Calculate slope (radians)
print("Calculating slope...")
wbt.slope(filled_dem, slope, units="degrees")

# Step 3: Calculate flow accumulation (specific contributing area)
print("Calculating flow accumulation...")
wbt.d8_flow_accumulation(filled_dem, flow_accum, 
                         out_type="specific contributing area",
                         clip=True,
                         )

# Call the LS computation
wbt.sediment_transport_index(
    sca=flow_accum,
    slope=slope,
    output=ls_output,
    sca_exponent=0.4,
    slope_exponent=1.3
)


# Step 4: Compute TWI
print("Computing Topographic Wetness Index (TWI)...")
wbt.wetness_index(sca=flow_accum, slope=slope, output=twi)


print("✅ All steps completed.")

#%%
# import contextily as ctx

# resolution = dem.rio.resolution()[0]
# # Load TWI raster
# twi_path = rootPath / twi
# twi_da = rxr.open_rasterio(twi_path, masked=True).squeeze()

# twi_da_cropped = twi_da.rio.clip(gdf_Majadas_selec.geometry, 
#                                     crs=gdf_Majadas_selec.crs)

# # Normalize TWI to [0, 1] range
# twi_da_norm = (twi_da_cropped - twi_da_cropped.min()) / (twi_da_cropped.max() - twi_da_cropped.min())
# twi_da_norm.name = "twi_norm"
# twi_da_web = twi_da_cropped.rio.reproject("EPSG:3857")

# fig, ax = plt.subplots(figsize=(8, 6))
# twi_da_web.plot(ax=ax,
#                 cmap='viridis',
#                 cbar_kwargs={'label': 'Topographic Wetness Index'},
#                 vmin=0,
#                 vmax=10,
#                 alpha=0.2)
# ctx.add_basemap(ax, crs=twi_da_web.rio.crs, 
#                 source=ctx.providers.Esri.WorldImagery
#                 )

#%%
import contextily as ctx

resolution = dem.rio.resolution()[0]
# Load TWI raster
twi_path = rootPath / twi
twi_da = rxr.open_rasterio(twi_path)
# twi_da.plot()

# twi_da = twi_da.rio.clip(gdf_Majadas_selec.geometry, 
#                         crs=gdf_Majadas_selec.crs)

# Normalize TWI to [0, 1] range
twi_da_norm = (twi_da - twi_da.min()) / (twi_da.max() - twi_da.min())
twi_da_norm.name = "twi_norm"
twi_da_web = twi_da.rio.reproject("EPSG:3857")
dem_da_web = dem.rio.reproject("EPSG:3857")

fig, ax = plt.subplots(figsize=(8, 6))

twi_da_web.plot(ax=ax,
                cmap='viridis',
                cbar_kwargs={'label': 'Topographic Wetness Index'},
                vmin=0,
                vmax=10,
                alpha=0.2)
ctx.add_basemap(ax, crs=twi_da_web.rio.crs, 
                source=ctx.providers.Esri.WorldImagery
                )

#%%
fig, axs = plt.subplots(1,2,sharey=True,figsize=(7,4))

dem_da_web.plot(ax=axs[0],
                cmap='terrain'
                )
twi_da_web.plot(ax=axs[1],
                cmap='viridis',
                cbar_kwargs={'label': 'Topographic Wetness Index'},
                vmin=0,
                vmax=10,
                alpha=0.6)
ctx.add_basemap(axs[1], crs=twi_da_web.rio.crs, 
                source=ctx.providers.Esri.WorldImagery
                )
plt.tight_layout()


#%%
# Plot
# fig, axes = plt.subplots(figsize=(8, 6))
# twi_da_cropped.plot(cmap='viridis', 
#             cbar_kwargs={'label': 'Topographic Wetness Index'},
#             vmin=0,
#             vmax=10
#             )

# plt.title(f'TWI - DEM:{project}; Res:{resolution}')
# plt.xlabel('Longitude')
# plt.ylabel('Latitude')
# plt.tight_layout()
# fig.savefig(figPath/f'Agramon_TWI_{project}_res_{resolution}.png')


# fig, axes = plt.subplots(figsize=(8, 6))
# twi_da_norm.plot(cmap='viridis', 
#             cbar_kwargs={'label': 'Normalised Topographic Wetness Index'},
#             vmin=0,
#             vmax=1
#             )
# plt.title(f'TWI - DEM:{project}; Res:{resolution}')

# plt.title('Topographic Wetness Index Normalised (TWI)')
# plt.xlabel('Longitude')
# plt.ylabel('Latitude')
# plt.tight_layout()
# fig.savefig(figPath/f'Agramon_TWI_norm_{project}_res_{resolution}.png')


#%%

# fig, ax = plt.subplots(figsize=(10, 8))
# gdf_Majadas_selec.plot(ax=ax, legend=True, edgecolor="black", alpha=0.5)
# ax.set_title("All Plot Boundaries")
# fig.savefig(figPath/'plotID_names.png')


