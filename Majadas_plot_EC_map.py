#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Majadas_plot_EC_map.py
======================
Inverted EM conductivity (EC, mS/m) as pixel maps (imshow, nearest) over a
satellite / orthophoto basemap, one panel per layer. Plot style follows
map_vs_truth_t1_L0.png.

Reads the *binned* NetCDF files already written by MajadasEM_invert.py:
    inverted/<project>/EC_binned_3d_RES_<res>_o_<label>_<scenario>.nc
(variables EC_binned3d(y, x, layer), alpha_mask(y, x, layer); CRS EPSG:32629).

Basemap options (--basemap):
    esri   : contextily Esri.WorldImagery (needs internet; same as MajadasEM_invert.py)
    tif    : local RGB GeoTIFF (--tif); reprojected to EPSG:32629 if needed
    leafmap: download Esri satellite once (geoutils.uBackground, else leafmap) -> raw/basemap/<project>_leafmap.tif
    pnoa   : download IGN PNOA orthophoto (WMS) once -> raw/basemap/<project>_pnoa.tif
    none   : white background

Examples
--------
python Majadas_plot_EC_map.py --project Secca \
    --nc inverted/Secca/EC_binned_3d_RES_10_o_CS-GPS-L2_fixed_conds_with_bounds.nc \
    --basemap esri --tdr raw/TDR/Majadas_coord_SWC_sensors.csv

python Majadas_plot_EC_map.py --project MULTIWATER --nc <file>.nc \
    --basemap tif --tif orthophoto.tif --local-axes --vmin 0 --vmax 60
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pyproj import Transformer

try:                                    # same import as MajadasEM_invert.py
    from geoutils import uEM
except ImportError:                     # uEM.py next to this script
    import uEM

import Majadas_utils as MajUtils

PROJECT_CRS = "EPSG:32629"              # UTM 29N, used by all inverted/*.nc


# --------------------------------------------------------------------------
# data helpers
# --------------------------------------------------------------------------
def load_ec_dataset(nc_path, var="EC_binned3d"):
    """Open a binned EC NetCDF; check dims; return the Dataset."""
    ds = xr.open_dataset(nc_path)
    if var not in ds:
        raise KeyError(f"{var!r} not in {nc_path}. Variables: {list(ds.data_vars)}")
    dims = ds[var].dims
    if set(dims) != {"y", "x", "layer"}:
        raise ValueError(f"{var} has dims {dims}; expected (y, x, layer). "
                         "Files with a 'z' dim (older runs) need ds.rename(z='layer').")
    return ds


def layer_titles(ds):
    """'0.00-0.10 m' style titles from the layer_bin depth coords, else 'Layer i'."""
    titles = []
    for i in range(ds.sizes["layer"]):
        try:
            top = float(ds["depth_top"].isel(layer_bin=i))
            bot = float(ds["depth_bottom"].isel(layer_bin=i))
            titles.append(f"> {top:.2f} m" if not np.isfinite(bot)
                          else f"{top:.2f}-{bot:.2f} m")
        except (KeyError, ValueError, TypeError):
            titles.append(f"layer {i}")
    return titles


def load_points(csv_path, x="X_ETRS89", y="Y_ETRS89", src_crs="EPSG:25830",
                dst_crs=PROJECT_CRS):
    """Station coordinates (TDR csv is ETRS89 / UTM 30N) -> project CRS."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    px, py = tr.transform(df[x].values, df[y].values)
    return np.c_[px, py], df


def load_em_points(nc_path, site, csv_path=None):
    """Unique EM measurement locations (project CRS) from the inversion csv written by Majadas_invert_v2.py.
    Default csv: inv_<label>_<site>_EM.csv in the folder of the .nc, label = text after '_o_' in the .nc name."""
    from pathlib import Path
    if csv_path is None:
        nc = Path(nc_path)
        label = nc.stem.split("_o_", 1)[-1]
        csv_path = nc.parent / f"inv_{label}_{site}_EM.csv"
    df = pd.read_csv(csv_path, usecols=["x", "y"])
    xy = np.unique(np.round(df[["x", "y"]].to_numpy(), 2), axis=0)      # rows repeat once per coil/layer set
    print(f"EM points: {len(xy)} unique locations from {csv_path}")
    return xy


def load_tir(tif_path, crs=PROJECT_CRS, vrange=None):
    """Thermal (TIR) orthophoto as a 2D DataArray (y, x) in the project CRS.
    Uses geoutils.uTIR.process_TIR_dataset when available (as in Majadas_TIR.py), else plain rioxarray.
    vrange=(lo, hi) masks values outside the range (e.g. (40, 70) removes trees/shadows as in Majadas_TIR.py)."""
    da = None
    try:
        from geoutils import uTIR
        da = uTIR.process_TIR_dataset(str(tif_path), name="TIR", crs=crs)
    except Exception as e:                                   # uTIR missing or failed: fall back
        print(f"uTIR.process_TIR_dataset not used ({type(e).__name__}); reading {tif_path} with rioxarray")
    if da is None:
        import rioxarray as rxr
        da = rxr.open_rasterio(tif_path, masked=True)
    if isinstance(da, xr.Dataset):
        da = da[list(da.data_vars)[0]]
    if "band" in da.dims:
        da = da.isel(band=0, drop=True)
    if da.rio.crs is None:
        da = da.rio.write_crs(crs)
    elif str(da.rio.crs) != crs:
        da = da.rio.reproject(crs)
    da = da.where(np.isfinite(da))
    if vrange is not None:
        da = da.where((da > vrange[0]) & (da < vrange[1]))
    print(f"TIR: {da.sizes['x']}x{da.sizes['y']} px, range {float(da.min()):.1f}-{float(da.max()):.1f}")
    return da


def check_tir_overlap(tir, ds, name="TIR"):
    """True if the TIR raster has valid pixels over the model footprint; otherwise print both extents and return False."""
    xmin, ymin, xmax, ymax = ds_bounds(ds, buffer_m=0.0)
    ix = np.where((tir.x.values >= xmin) & (tir.x.values <= xmax))[0]       # works for ascending or descending y
    iy = np.where((tir.y.values >= ymin) & (tir.y.values <= ymax))[0]
    ok = ix.size > 0 and iy.size > 0 and bool(np.isfinite(tir.values[np.ix_(iy, ix)]).any())
    if not ok:
        print(f"WARNING: {name} has no valid pixels over the EC model, so no TIR is drawn.\n"
              f"  model extent (EPSG:32629): x {xmin:.0f}-{xmax:.0f}, y {ymin:.0f}-{ymax:.0f}\n"
              f"  TIR   extent (EPSG:32629): x {float(tir.x.min()):.0f}-{float(tir.x.max()):.0f}, "
              f"y {float(tir.y.min()):.0f}-{float(tir.y.max()):.0f}\n"
              f"  -> wrong raster for this site, wrong CRS in the file, or everything outside --tir-range.")
    return ok


def load_tif_basemap(tif_path, crs=PROJECT_CRS):
    """RGB GeoTIFF as display-ready basemap in the project CRS."""
    import rioxarray as rxr
    da = rxr.open_rasterio(tif_path)
    if da.rio.crs is None:
        raise ValueError(f"{tif_path} has no CRS; assign it first (gdal_edit / QGIS).")
    if str(da.rio.crs) != crs:
        da = da.rio.reproject(crs)
    arr = da.values.astype(float)
    if arr.max() > 1.0:
        arr = arr / 255.0
    da = da.copy(data=arr)
    if "band" in da.dims and da.sizes["band"] == 4:       # drop alpha band
        da = da.isel(band=slice(0, 3))
    return da



# --------------------------------------------------------------------------
# basemap download (run once, cached as GeoTIFF)
# --------------------------------------------------------------------------
PNOA_WMS = "https://www.ign.es/wms-inspire/pnoa-ma"     # same WMS as Majadas_GIS.qgz
PNOA_LAYER = "OI.OrthoimageCoverage"


def ds_bounds(ds, buffer_m=30.0):
    """(xmin, ymin, xmax, ymax) of a grid Dataset in EPSG:32629, plus a buffer."""
    return (float(ds.x.min()) - buffer_m, float(ds.y.min()) - buffer_m,
            float(ds.x.max()) + buffer_m, float(ds.y.max()) + buffer_m)


def fetch_basemap_tif(bounds, out_tif, source="leafmap", zoom=19, res=0.25,
                      overwrite=False):
    """
    Download an RGB image of `bounds` (EPSG:32629) to a GeoTIFF; reuse it if it exists.

    source = 'leafmap' : leafmap.tms_to_geotiff, Esri World Imagery tiles (needs: pip install leafmap)
             'pnoa'    : IGN PNOA orthophoto through its WMS (pixel size `res` m, max 4000 px per side)
    """
    out_tif = Path(out_tif)
    if out_tif.exists() and not overwrite:
        return out_tif
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    xmin, ymin, xmax, ymax = bounds
    if source == "leafmap":
        t = Transformer.from_crs(PROJECT_CRS, "EPSG:4326", always_xy=True)
        w, s_ = t.transform(xmin, ymin)
        e, n = t.transform(xmax, ymax)
        try:                                            # your package: native tile downloader, no GDAL needed
            try:
                from geoutils import uBackground as ub
            except ImportError:
                import uBackground as ub
            ub.download_background([w, s_, e, n], str(out_tif), zoom=zoom, source="Satellite", overwrite=True)
        except ImportError:                             # fallback: leafmap itself (needs GDAL python bindings)
            import leafmap
            fn = getattr(leafmap, "map_tiles_to_geotiff", None) or leafmap.tms_to_geotiff
            fn(output=str(out_tif), bbox=[w, s_, e, n], zoom=zoom, source="Satellite", overwrite=True)
    elif source == "pnoa":
        import io, requests, rasterio
        from PIL import Image
        from rasterio.transform import from_bounds
        t = Transformer.from_crs(PROJECT_CRS, "EPSG:25830", always_xy=True)
        xs, ys = zip(t.transform(xmin, ymin), t.transform(xmax, ymax),
                     t.transform(xmin, ymax), t.transform(xmax, ymin))
        b = (min(xs), min(ys), max(xs), max(ys))
        wpx = int(min(4000, round((b[2] - b[0]) / res)))
        hpx = int(min(4000, round((b[3] - b[1]) / res)))
        r = requests.get(PNOA_WMS, timeout=120, params=dict(
            SERVICE="WMS", VERSION="1.1.1", REQUEST="GetMap", LAYERS=PNOA_LAYER,
            STYLES="", SRS="EPSG:25830", BBOX=",".join(f"{v:.3f}" for v in b),
            WIDTH=wpx, HEIGHT=hpx, FORMAT="image/png"))
        r.raise_for_status()
        if "image" not in r.headers.get("Content-Type", ""):
            raise RuntimeError(f"PNOA WMS did not return an image: {r.text[:300]}")
        arr = np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))
        with rasterio.open(out_tif, "w", driver="GTiff", height=hpx, width=wpx, count=3,
                           dtype="uint8", crs="EPSG:25830",
                           transform=from_bounds(*b, wpx, hpx)) as dst:
            dst.write(arr.transpose(2, 0, 1))
    else:
        raise ValueError(f"unknown source {source!r}")
    return out_tif


def resolve_basemap(basemap, tif, ds, root=".", project=None, zoom=19):
    """Turn --basemap leafmap|pnoa into ('tif', cached_path); pass other choices through."""
    if basemap in ("leafmap", "pnoa"):
        out = Path(root) / "raw" / "basemap" / f"{project or 'area'}_{basemap}.tif"
        return "tif", str(fetch_basemap_tif(ds_bounds(ds), out, source=basemap, zoom=zoom))
    return basemap, tif

# --------------------------------------------------------------------------
# main figure
# --------------------------------------------------------------------------
def plot_ec_layers_on_basemap(
        ds, var="EC_binned3d", layers=None, basemap="esri", tif=None,
        polygons=None, points=None, point_label="TDR stations",
        cmap="viridis", vmin=None, vmax=None, alpha=0.8, use_alpha_mask=True,
        local_axes=False, pad_m=None, ncols=3, title=None, zoom=None,
        out_png=None, dpi=300, titles=None, label="EC"):
    """
    One 'imshow, nearest' panel per layer over a basemap.

    ds         : Dataset with var(y, x, layer), 1D x / y [m, EPSG:32629]
    basemap    : 'esri' | 'tif' | 'none'  (use resolve_basemap() for 'leafmap' / 'pnoa')
    points     : (N, 2) array in EPSG:32629, drawn as white triangles
    polygons   : GeoDataFrame in EPSG:32629 (red outline)
    titles     : optional list of panel titles (one per layer); label = quantity name
    local_axes : show x, y as metres from the SW corner of the grid
    use_alpha_mask : make cells without data transparent (ds.alpha_mask)
    vmin/vmax  : shared by all panels (default 2nd / 98th percentile)
    """
    da = ds[var]
    layers = list(range(da.sizes["layer"])) if layers is None else list(layers)
    titles = layer_titles(ds) if titles is None else list(titles)

    xs, ys = ds.x.values, ds.y.values
    dx, dy = np.abs(np.diff(xs)).mean(), np.abs(np.diff(ys)).mean()
    extent = [xs.min() - dx / 2, xs.max() + dx / 2, ys.min() - dy / 2, ys.max() + dy / 2]
    pad = (3 * max(dx, dy)) if pad_m is None else pad_m
    xlim, ylim = (extent[0] - pad, extent[1] + pad), (extent[2] - pad, extent[3] + pad)

    vals = da.isel(layer=layers).values
    vmin = float(np.nanpercentile(vals, 2)) if vmin is None else vmin
    vmax = float(np.nanpercentile(vals, 98)) if vmax is None else vmax

    if basemap == "tif" and tif is None:
        raise ValueError("--basemap tif needs --tif")
    bm = load_tif_basemap(tif) if basemap == "tif" else None

    n = len(layers)
    nrows = int(np.ceil(n / ncols))
    ncols = min(ncols, n)
    aspect = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True,
                             figsize=(5.2 * ncols, (4.4 * aspect + 1.3) * nrows))
    axes = axes.ravel()
    x0, y0 = (extent[0], extent[2]) if local_axes else (0.0, 0.0)

    for ax, li in zip(axes, layers):
        ax.set_facecolor("white")
        if bm is not None:
            if "band" in bm.dims and bm.sizes["band"] == 1:      # e.g. thermal orthophoto
                bm.isel(band=0).plot.imshow(ax=ax, cmap="gray", add_colorbar=False)
            else:
                bm.plot.imshow(ax=ax, rgb="band", add_colorbar=False)
        arr = da.isel(layer=li).values
        a = alpha
        if use_alpha_mask and "alpha_mask" in ds:
            m = ds["alpha_mask"].isel(layer=li).values
            a = np.where(np.isfinite(arr) & (m > 0), alpha, 0.0)
        else:
            a = np.where(np.isfinite(arr), alpha, 0.0)
        im = ax.imshow(arr, origin="lower", extent=extent, cmap=cmap, vmin=vmin,
                       vmax=vmax, alpha=a, interpolation="nearest", aspect="equal",
                       zorder=2)
        if polygons is not None:
            polygons.boundary.plot(ax=ax, color="red", linewidth=1.2, zorder=3)
        if points is not None:
            ax.scatter(points[:, 0], points[:, 1], marker="^", s=55, c="white",
                       edgecolors="k", linewidths=1.0, zorder=5,
                       label=point_label if li == layers[0] else None)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        if basemap == "esri":
            import contextily as ctx
            kw = {} if zoom is None else {"zoom": zoom}
            ctx.add_basemap(ax, crs=PROJECT_CRS, source=ctx.providers.Esri.WorldImagery,
                            zorder=1, **kw)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

        letter = "abcdefghijkl"[layers.index(li)]
        ax.set_title(f"({letter}) {label}, {titles[li]}", fontsize=9)
        ax.set_xlabel("x [m]" if local_axes else "Easting [m]", fontsize=8)
        ax.set_ylabel("y [m]" if local_axes else "Northing [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, o=x0: f"{v - o:.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, o=y0: f"{v - o:.0f}"))
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("mS/m", fontsize=8)
        cb.ax.tick_params(labelsize=7)

    for ax in axes[n:]:
        ax.axis("off")
    if points is not None:
        axes[0].legend(loc="upper left", fontsize=7, framealpha=0.9)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95] if title else None)
    if out_png:
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    return fig, axes


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nc", required=True, help="binned EC NetCDF")
    p.add_argument("--project", default=None, help="Secca | MULTIWATER | Sinnika | ... "
                   "(adds the AOI polygon when one exists)")
    p.add_argument("--root", default=".", help="repo root")
    p.add_argument("--var", default="EC_binned3d")
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--basemap", choices=["esri", "tif", "leafmap", "pnoa", "none"], default="esri")
    p.add_argument("--tif", default=None)
    p.add_argument("--tdr", default=None, help="TDR / station csv (X_ETRS89, Y_ETRS89)")
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--vmin", type=float, default=None)
    p.add_argument("--vmax", type=float, default=None)
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--no-mask", action="store_true", help="ignore alpha_mask")
    p.add_argument("--local-axes", action="store_true")
    p.add_argument("--ncols", type=int, default=3)
    p.add_argument("--zoom", type=int, default=None, help="contextily zoom level")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    root = Path(a.root)
    ds = load_ec_dataset(a.nc, a.var)
    gdf = None
    if a.project:
        gdf, _, _ = MajUtils.get_project_settings(a.project, root)
        if gdf is not None:
            gdf = gdf.to_crs(PROJECT_CRS)
    pts = load_points(a.tdr)[0] if a.tdr else None

    out = a.out or str(root / "figures" / (a.project or "EC") /
                       f"EC_map_{Path(a.nc).stem}_{a.basemap}.png")
    basemap, tif = resolve_basemap(a.basemap, a.tif, ds, root, a.project,
                                   a.zoom or 19)
    plot_ec_layers_on_basemap(
        ds, var=a.var, layers=a.layers, basemap=basemap, tif=tif, polygons=gdf,
        points=pts, cmap=a.cmap, vmin=a.vmin, vmax=a.vmax, alpha=a.alpha,
        use_alpha_mask=not a.no_mask, local_axes=a.local_axes, ncols=a.ncols,
        zoom=a.zoom, title=f"{a.project or ''} inverted EC  ({Path(a.nc).stem})",
        out_png=out)
    print("saved", out)


if __name__ == "__main__":
    main()
