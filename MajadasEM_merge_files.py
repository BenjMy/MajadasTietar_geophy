#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 19:09:14 2025
"""
import pandas as pd
from pathlib import Path 
import geopandas as gpd


#%%
rootPath = Path('.')
rawDir = rootPath / 'raw/EM6L/'
targetProjection='EPSG:32629'

#%% Preprocessing
fileMergeName = 'merged_tmp.DAT'
fileMergeName = 'MAJ_Secca_merged.DAT'
fileMergeName = 'MAJ_SM_merged.DAT'

file2merge = [
            # '05FLO1',
            # '01MAJ',
            # 'MAJ3', 
            # '05MAJCTE',
            # '06MAJCTE',
            'MAJSM1',
            'MAJSM2'
            ]

# Read and append into one DataFrame
df_all = pd.concat(
    [pd.read_csv(f'{rawDir}/{fname}.DAT',sep='\t',) for fname in file2merge],
    ignore_index=True
)
df_all.to_csv(f'{rawDir}/{fileMergeName}', sep='\t',index=False)


gdf_Majadas = gpd.read_file(rootPath/'shapefiles/Tech4Agro_AOIs.geojson')
gdf_Majadas = gdf_Majadas.to_crs(targetProjection)
gdf_Majadas_selec = gpd.read_file(rootPath/'shapefiles/multiwater.shp')

# fig, ax = plt.subplots()
