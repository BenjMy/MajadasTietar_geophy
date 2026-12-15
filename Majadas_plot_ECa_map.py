#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Majadas_plot_ECa_map.py
=======================
Apparent conductivity (ECa, mS/m) per coil as pixel maps over a basemap.
Reads the preprocessed files prepro/<project>/*.DAT (tab separated; columns
x, y in EPSG:32629 and HCP0.20 ... HCP1.50 in mS/m), bins the points onto a
regular grid (median per cell) and reuses plot_ec_layers_on_basemap
(Majadas_plot_EC_map.py): same style, basemap options, TDR / AOI overlays.

Example
-------
python Majadas_plot_ECa_map.py --project Secca \
    --dat prepro/Secca/corDrift_MAJ_Secca_merged.DAT --res 5 \
    --coils HCP0.20 HCP0.72 HCP1.50 --basemap esri --tdr raw/TDR/Majadas_coord_SWC_sensors.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import binned_statistic_2d
from scipy.spatial import cKDTree

import Majadas_utils as MajUtils
from Majadas_plot_EC_map import (plot_ec_layers_on_basemap, load_points,
                                 resolve_basemap, PROJECT_CRS)

COILS = ["HCP0.20", "HCP0.33", "HCP0.50", "HCP0.72", "HCP1.03", "HCP1.50"]


def grid_eca(df, coils, res=5.0, max_dist=None):
    """Median ECa per res x res cell -> Dataset var ECa(y, x, layer), plus alpha_mask."""
    x, y = df["x"].values, df["y"].values
    xe = np.arange(np.floor(x.min() / res) * res, x.max() + res, res)
    ye = np.arange(np.floor(y.min() / res) * res, y.max() + res, res)
    xc, yc = xe[:-1] + res / 2, ye[:-1] + res / 2
    layers, counts = [], None
    for c in coils:
        ok = np.isfinite(df[c].values)
        st = binned_statistic_2d(x[ok], y[ok], df[c].values[ok], "median", bins=[xe, ye])
        layers.append(st.statistic.T)                      # (y, x)
        if counts is None:
            counts = binned_statistic_2d(x[ok], y[ok], None, "count", bins=[xe, ye]).statistic.T
    arr = np.stack(layers, axis=-1)
    mask = np.repeat((counts > 0)[..., None], len(coils), axis=-1).astype(float)
    return xr.Dataset({"ECa": (("y", "x", "layer"), arr),
                       "alpha_mask": (("y", "x", "layer"), mask)},
                      coords={"y": yc, "x": xc, "layer": np.arange(len(coils))})


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dat", required=True)
    p.add_argument("--project", default=None)
    p.add_argument("--root", default=".")
    p.add_argument("--coils", nargs="*", default=["HCP0.20", "HCP0.72", "HCP1.50"])
    p.add_argument("--res", type=float, default=5.0, help="pixel size [m]")
    p.add_argument("--basemap", choices=["esri", "tif", "leafmap", "pnoa", "none"], default="esri")
    p.add_argument("--tif", default=None)
    p.add_argument("--tdr", default=None)
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--vmin", type=float, default=None)
    p.add_argument("--vmax", type=float, default=None)
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--local-axes", action="store_true")
    p.add_argument("--zoom", type=int, default=None)
    p.add_argument("--ncols", type=int, default=3)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    root = Path(a.root)
    df = pd.read_csv(a.dat, sep="\t")
    missing = [c for c in a.coils if c not in df.columns]
    if missing:
        raise KeyError(f"{missing} not in {a.dat}. Columns: {list(df.columns)}")
    ds = grid_eca(df, a.coils, a.res)
    gdf = None
    if a.project:
        gdf, _, _ = MajUtils.get_project_settings(a.project, root)
        if gdf is not None:
            gdf = gdf.to_crs(PROJECT_CRS)
    pts = load_points(a.tdr)[0] if a.tdr else None
    out = a.out or str(root / "figures" / (a.project or "ECa") /
                       f"ECa_map_{Path(a.dat).stem}_{a.basemap}.png")
    basemap, tif = resolve_basemap(a.basemap, a.tif, ds, root, a.project, a.zoom or 19)
    plot_ec_layers_on_basemap(
        ds, var="ECa", basemap=basemap, tif=tif, polygons=gdf, points=pts,
        cmap=a.cmap, vmin=a.vmin, vmax=a.vmax, alpha=a.alpha, local_axes=a.local_axes,
        ncols=a.ncols, zoom=a.zoom, titles=a.coils, label="ECa",
        title=f"{a.project or ''} apparent conductivity ({Path(a.dat).stem}, {a.res:g} m pixels)",
        out_png=out)
    print("saved", out)


if __name__ == "__main__":
    main()
