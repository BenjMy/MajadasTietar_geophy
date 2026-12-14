#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  5 15:03:34 2025
"""


import os
import numpy as np
import sys
import pandas as pd
from emagpy import Problem # import the main Problem class from emagpy
from matplotlib import pyplot as plt
from pathlib import Path
import rioxarray as rxr
import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from shapely.geometry import Polygon, MultiPolygon
from datetime import datetime, timedelta
import random
import xarray as xr
from scipy.interpolate import griddata

from affine import Affine



def get_project_settings(project, root_path, EC_TargetResolution=None):
    """
    Returns project-specific parameters: gdf_Majadas_selec, window_prj, EC_TargetResolution.

    Parameters:
    - project (str): Project name
    - root_path (Path or str): Root path where shapefiles are stored

    Returns:
    - tuple: (gdf_Majadas_selec, window_prj, EC_TargetResolution)
    """
    root_path = Path(root_path)

    if project == 'Secca':
        gdf_Majadas_selec = gpd.read_file(root_path / 'shapefiles/secca2.shp')
        window_prj = 2
        if EC_TargetResolution is None:
            EC_TargetResolution = 10
    elif project == 'MULTIWATER':
        gdf_Majadas_selec = gpd.read_file(root_path / 'shapefiles/multiwater.shp')
        window_prj = 5
        if EC_TargetResolution is None:
            EC_TargetResolution = 30
    elif 'Sinnika' in project:
        gdf_Majadas_selec = None
        window_prj = 1
        if EC_TargetResolution is None:
            EC_TargetResolution = 2
    elif 'RyC' in project:
        gdf_Majadas_selec = None
        window_prj = 1
        if EC_TargetResolution is None:
            EC_TargetResolution = 2
    else:
        gdf_Majadas_selec = None
        window_prj = 2
        if EC_TargetResolution is None:
            EC_TargetResolution = 1

    return gdf_Majadas_selec, window_prj, EC_TargetResolution

 

