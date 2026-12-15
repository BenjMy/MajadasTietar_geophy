#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Majadas_3D_EC.py
================
3D versions of the EC pixel maps (same imshow-style cells as the 2D figures):

  1. exploded stack : the horizontal slices (one per layer) below a satellite-image plane
  2. cutaway block  : the full block, stepped cut-away exposing each layer and two vertical sections,
                      satellite-image plane floating above

Themes
  --theme paper (default) : white background, print size (7.2 in wide), PNG 300 dpi + vector PDF, no titles
  --theme dark            : 16:9 dark slide style

The satellite plane is a marked PLACEHOLDER unless --basemap tif|pnoa|leafmap is given.
Reads the binned NetCDF from Majadas_invert_v2.py (EC_binned3d(y, x, layer), alpha_mask,
depth_top / depth_bottom on layer_bin). Depth is vertically exaggerated and labelled with true depths.

Examples
--------
python Majadas_3D_EC.py --nc inverted/Secca/EC_binned_3d_RES_10_o_CS-LBFGSB-noHCP020.nc --site Secca \
    --tdr raw/TDR/Majadas_coord_SWC_sensors.csv --outdir figures_paper
python Majadas_3D_EC.py ... --basemap pnoa        # real image (or leafmap; or: --basemap tif --tif f.tif)
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

THEMES = {
    "dark": dict(BG="#0b1020", PANEL="#131a2e", TXT="#f2f5fb", MUTED="#9aa6c1", ACCENT="#35d0c0",
                 NODATA="#56627f", FRAME="#8fa0c8", SPINE="#2a3556", GRID="#1d2744", PH_A="#1d2a52",
                 PH_B="#16203f", PH_TXT="#cfe9ff", EDGE=(0, 0, 0, 0.2), MARK_EDGE="#0b1020", FLAG="#b3261e",
                 UNIT="mS/m", FIG=(13.333, 7.5), FS=1.0, MS=1.0, ZOOM=1.0),
    "paper": dict(BG="#ffffff", PANEL="#f4f5f7", TXT="#1f2430", MUTED="#4d5568", ACCENT="#00897b",
                  NODATA="#d9dde6", FRAME="#6b7488", SPINE="#9aa3b5", GRID="#e6e9ef", PH_A="#eef1f6",
                  PH_B="#e0e5ee", PH_TXT="#3a4a68", EDGE=(1, 1, 1, 0.6), MARK_EDGE="#1f2430", FLAG="#c62828",
                  UNIT=r"mS m$^{-1}$", FIG=(6.6, 4.05), FS=0.54, MS=0.30, ZOOM=1.0),
}
T = {}
CMAP = plt.get_cmap("viridis")


def set_theme(name):
    T.clear()
    T.update(THEMES[name])
    T["name"] = name
    plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def F(x):            # font size: unchanged for slides, scaled (min 6.3 pt) for the print-size figure
    return x if T["name"] == "dark" else max(6.3, x * T["FS"])


def M(x):            # marker area
    return x * T["MS"]


set_theme("paper")


# ----------------------------------------------------------------------------- data
def load(nc, var="EC_binned3d"):
    ds = xr.open_dataset(nc)
    da = ds[var].transpose("y", "x", "layer")
    arr = da.values.astype(float)
    if "alpha_mask" in ds:
        arr = np.where(ds["alpha_mask"].transpose("y", "x", "layer").values > 0, arr, np.nan)
    xs, ys = ds.x.values, ds.y.values
    dx, dy = np.abs(np.diff(xs)).mean(), np.abs(np.diff(ys)).mean()
    x0, y0 = xs.min() - dx / 2, ys.min() - dy / 2
    xe = np.r_[xs - dx / 2, xs[-1] + dx / 2] - x0
    ye = np.r_[ys - dy / 2, ys[-1] + dy / 2] - y0
    return arr, xe, ye, ds["depth_top"].values, ds["depth_bottom"].values, (x0, y0)


def _quad(x0, x1, y0, y1, z):
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


def _style3d(ax, xlim, ylim, zlim, box, elev=28, azim=-58):
    ax.computed_zorder = False
    ax.set_facecolor(T["BG"])
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
    ax.set_box_aspect(box, zoom=T["ZOOM"])
    ax.view_init(elev=elev, azim=azim)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0) if T["name"] == "paper" else (0, 0, 0, 0))
        a.line.set_color(T["SPINE"])
        a._axinfo["grid"].update(color=T["GRID"], linewidth=0.5)
        a.set_tick_params(colors=T["MUTED"], labelsize=F(8), pad=1)
    ax.set_xlabel("x (m)" if T["name"] == "paper" else "x [m]", color=T["MUTED"], fontsize=F(9), labelpad=2)
    ax.set_ylabel("y (m)" if T["name"] == "paper" else "y [m]", color=T["MUTED"], fontsize=F(9), labelpad=2)


def _header(fig, site, title, subtitle):
    if T["name"] == "paper":
        fig.text(0.015, 0.965, site, color=T["TXT"], fontsize=F(12), fontweight="bold", va="center")
        return
    fig.text(0.04, 0.95, f"{site}  \u00B7  {title}", color=T["TXT"], fontsize=24, fontweight="bold", va="center")
    fig.text(0.04, 0.905, subtitle, color=T["MUTED"], fontsize=12.5, va="center")


def _layer_name(i, top, bot):
    if T["name"] == "paper":
        return f"Layer {i + 1}: " + (f">{top[i]:.1f} m" if not np.isfinite(bot[i]) else f"{top[i]:.1f}\u2013{bot[i]:.1f} m")
    return f"Layer {i + 1}  \u00B7  " + (f"> {top[i]:.1f} m" if not np.isfinite(bot[i]) else f"{top[i]:.1f} \u2013 {bot[i]:.1f} m")


def tight_bbox(fig, pad_in=0.04):
    """Bounding box (inches) of everything that is not background, so the saved file has no empty margins."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    bg = np.array([int(round(255 * c)) for c in to_rgb(T["BG"])])
    mask = np.abs(buf - bg).sum(-1) > 12
    ys, xs = np.where(mask)
    h = buf.shape[0]
    dpi = fig.dpi
    x0, x1 = xs.min() / dpi - pad_in, (xs.max() + 1) / dpi + pad_in
    y0, y1 = (h - ys.max() - 1) / dpi - pad_in, (h - ys.min()) / dpi + pad_in
    return Bbox([[max(x0, 0), max(y0, 0)], [min(x1, fig.get_figwidth()), min(y1, fig.get_figheight())]])


def _save(fig, out, dpi):
    if not out:
        return
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    bb = tight_bbox(fig)
    fig.savefig(out, dpi=dpi, facecolor=T["BG"], bbox_inches=bb)
    if T["name"] == "paper":
        fig.savefig(str(Path(out).with_suffix(".pdf")), facecolor=T["BG"], bbox_inches=bb)   # vector copy


# ----------------------------------------------------------------------------- satellite plane
def _sample_basemap(bm, xu, yu):
    sel = bm.sel(x=xr.DataArray(xu, dims="pts"), y=xr.DataArray(yu, dims="pts"), method="nearest").values
    sel = np.clip(sel[:3] if sel.shape[0] >= 3 else np.repeat(sel[:1], 3, 0), 0, 1).T
    x0b, y0b, x1b, y1b = [float(v) for v in (bm.x.min(), bm.y.min(), bm.x.max(), bm.y.max())]
    out = (xu < x0b) | (xu > x1b) | (yu < y0b) | (yu > y1b)
    sel[out] = to_rgb(T["PANEL"])
    return sel


def satellite_plane(ax, z, Lx, Ly, origin, bm=None, footprint=None, points=None, label="Satellite image",
                    zorder=1, nq=(110, 80)):
    """Plane at height z with the satellite image (bm: RGB DataArray, EPSG:32629) or a marked placeholder."""
    x0, y0 = origin
    nxq, nyq = nq
    xe = np.linspace(0, Lx, nxq + 1)
    ye = np.linspace(0, Ly, nyq + 1)
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    XC, YC = np.meshgrid(xc, yc)
    if bm is not None:
        cols = [(*c, 1.0) for c in _sample_basemap(bm, XC.ravel() + x0, YC.ravel() + y0)]
    else:
        chk = ((np.floor(XC / 25) + np.floor(YC / 25)) % 2).ravel()
        base = np.where(chk[:, None] > 0, np.array(to_rgb(T["PH_A"])), np.array(to_rgb(T["PH_B"])))
        if footprint is not None:
            fx, fy, fmask = footprint
            ix = np.clip(np.searchsorted(fx, XC.ravel()) - 1, 0, fmask.shape[1] - 1)
            iy = np.clip(np.searchsorted(fy, YC.ravel()) - 1, 0, fmask.shape[0] - 1)
            inside = fmask[iy, ix]
            tint = 0.55 if T["name"] == "dark" else 0.35
            base[inside] = base[inside] * (1 - tint) + np.array(to_rgb(T["ACCENT"])) * tint
        cols = [(*c, 1.0) for c in base]
    polys = [_quad(xe[i], xe[i + 1], ye[j], ye[j + 1], z) for j in range(nyq) for i in range(nxq)]
    pc = Poly3DCollection(polys, facecolors=cols, edgecolors="none", linewidths=0)
    pc.set_zorder(zorder)
    ax.add_collection3d(pc)
    ax.plot([0, Lx, Lx, 0, 0], [0, 0, Ly, Ly, 0], [z] * 5, color=T["FRAME"], lw=0.8, zorder=zorder + 0.5)
    if bm is None:
        ax.text(0.5 * Lx, 0.5 * Ly, z, "Satellite image\n(placeholder)", color=T["PH_TXT"], fontsize=F(15),
                fontweight="bold", ha="center", va="center", zorder=zorder + 0.6, linespacing=1.3)
    if points is not None:
        ax.scatter(points[:, 0] - x0, points[:, 1] - y0, [z] * len(points), marker="^", s=M(80), c="white",
                   edgecolors=T["MARK_EDGE"], linewidths=0.9, depthshade=False, zorder=zorder + 0.7)
    ax.text(-0.06 * Lx, 0.0, z, label, color=T["TXT"], fontsize=F(12.5), fontweight="bold", ha="right",
            va="center", zorder=30)
    return pc


# ----------------------------------------------------------------------------- 1. exploded stack
def exploded_stack(nc, site, points=None, subtitle="", flag_layers=(), bm=None, out=None, dpi=300):
    arr, xe, ye, top, bot, (x0, y0) = load(nc)
    ny, nx, nl = arr.shape
    Lx, Ly = xe[-1], ye[-1]
    gap = 0.36 * max(Lx, Ly)
    zpos = [-i * gap for i in range(nl)]
    zsat = gap
    fig = plt.figure(figsize=T["FIG"], facecolor=T["BG"])
    ax = fig.add_axes([0.10 if T["name"] == "paper" else 0.0, 0.0 if T["name"] == "paper" else 0.02, 0.75 if T["name"] == "paper" else 0.80, 0.98 if T["name"] == "paper" else 0.88], projection="3d")
    zspan = zsat - zpos[-1] + 0.15 * gap
    _style3d(ax, (0, Lx), (0, Ly), (zpos[-1] - 0.05 * gap, zsat + 0.1 * gap), (Lx, Ly, zspan * 0.8),
             elev=22, azim=-62)
    ax.set_zticks([])
    ax.zaxis.line.set_visible(False)

    norms = []
    for il in range(nl):
        v = arr[:, :, il][np.isfinite(arr[:, :, il])]
        vmin, vmax = np.floor(np.percentile(v, 2)), np.ceil(np.percentile(v, 98))
        norms.append(Normalize(vmin, vmax if vmax - vmin >= 1 else vmin + 1))
    for il in range(nl - 1, -1, -1):
        z = zpos[il]
        polys, cols = [], []
        for iy in range(ny):
            for ix in range(nx):
                val = arr[iy, ix, il]
                polys.append(_quad(xe[ix], xe[ix + 1], ye[iy], ye[iy + 1], z))
                cols.append(CMAP(norms[il](val)) if np.isfinite(val) else (*to_rgb(T["NODATA"]), 0.55))
        pc = Poly3DCollection(polys, facecolors=cols, edgecolors=T["EDGE"], linewidths=0.2)
        pc.set_zsort("min")
        pc.set_zorder(1 + (nl - 1 - il))
        ax.add_collection3d(pc)
        ax.plot([0, Lx, Lx, 0, 0], [0, 0, Ly, Ly, 0], [z] * 5, color=T["FRAME"], lw=0.8, zorder=1.5 + (nl - 1 - il))
        ax.text(-0.06 * Lx, 0.0, z, _layer_name(il, top, bot), color=T["TXT"], fontsize=F(12.5), fontweight="bold",
                ha="right", va="center", zorder=30)
        if il in flag_layers:
            ax.text(0.5 * Lx, 0.5 * Ly, z + 0.02 * gap, "poorly constrained", color="white", fontsize=F(11),
                    fontweight="bold", ha="center", va="center", zorder=35,
                    bbox=dict(boxstyle="round,pad=0.4", fc=T["FLAG"], ec="none", alpha=0.92))
    satellite_plane(ax, zsat, Lx, Ly, (x0, y0), bm=bm, footprint=(xe, ye, np.isfinite(arr[:, :, 0])),
                    points=points, zorder=1 + nl + 1)
    for cx, cy in [(0, 0), (Lx, 0), (Lx, Ly), (0, Ly)]:
        ax.plot([cx, cx], [cy, cy], [zpos[-1], zsat], color=T["FRAME"], lw=0.6, ls=":", alpha=0.8, zorder=0.5)

    _header(fig, site, "inverted EC, slice by slice", subtitle)
    c0, step, hh = (0.52, 0.215, 0.15) if T["name"] == "dark" else (0.60, 0.25, 0.12)
    for il in range(nl):
        cbx = 0.915 if T["name"] == "dark" else 0.87
        cax = fig.add_axes([cbx, c0 - il * step, 0.013 if T["name"] == "dark" else 0.018, hh], facecolor=T["BG"])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norms[il], cmap=CMAP), cax=cax)
        cb.ax.tick_params(colors=T["MUTED"], labelsize=F(8), length=2)
        cb.outline.set_edgecolor(T["SPINE"])
        fig.text(cbx + 0.0065, c0 - il * step + hh + 0.022, f"Layer {il + 1}", color=T["TXT"], fontsize=F(10),
                 fontweight="bold", ha="center")
        fig.text(cbx + 0.0065, c0 - il * step - 0.022, T["UNIT"], color=T["MUTED"], fontsize=F(8.5), ha="center", va="top")
    if T["name"] == "dark":
        foot = ("\u25B2 TDR stations   \u00B7   " if points is not None else "") + \
               ("" if bm is not None else "Satellite plane = placeholder   \u00B7   ") + \
               "Slice spacing is schematic   \u00B7   colour scale differs per slice"
        fig.text(0.04, 0.02, foot, color=T["MUTED"], fontsize=9)
    _save(fig, out, dpi)
    return fig


# ----------------------------------------------------------------------------- 2. cutaway block
def cutaway_block(nc, site, points=None, subtitle="", flag_layers=(), vmin=2, vmax=60, zmax=2.2,
                  cut=((0.46, 0.50), (0.68, 0.30)), bm=None, out=None, dpi=300):
    arr, xe, ye, top, bot, (x0, y0) = load(nc)
    ny, nx, nl = arr.shape
    Lx, Ly = xe[-1], ye[-1]
    ztop = np.asarray(top, float)
    zbot = np.where(np.isfinite(bot), bot, zmax)
    vex = 0.30 * max(Lx, Ly) / zmax
    Z = lambda d: -d * vex
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    XX, YY = np.meshgrid(xc, yc)
    present = np.ones((ny, nx, nl), bool)
    for il in range(min(nl - 1, len(cut))):
        fx, fy = cut[il]
        present[:, :, il] = ~((XX > fx * Lx) & (YY < fy * Ly))
        for jl in range(il):
            present[:, :, jl] &= present[:, :, il]
    norm = LogNorm(max(vmin, 0.5), vmax)
    polys, cols = [], []

    def colour(iy, ix, il, shade):
        v = arr[iy, ix, il]
        c = np.array(CMAP(norm(v))[:3]) if np.isfinite(v) else np.array(to_rgb(T["NODATA"]))
        return (*(c * shade), 1.0 if np.isfinite(v) else 0.7)

    def has(iy, ix, il):
        return 0 <= iy < ny and 0 <= ix < nx and present[iy, ix, il]

    for il in range(nl):
        z_t, z_b = Z(ztop[il]), Z(zbot[il])
        for iy in range(ny):
            for ix in range(nx):
                if not present[iy, ix, il]:
                    continue
                xa, xb, ya, yb = xe[ix], xe[ix + 1], ye[iy], ye[iy + 1]
                if il == 0 or not present[iy, ix, il - 1]:
                    polys.append(_quad(xa, xb, ya, yb, z_t)); cols.append(colour(iy, ix, il, 1.0))
                if not has(iy, ix + 1, il):
                    polys.append([(xb, ya, z_t), (xb, yb, z_t), (xb, yb, z_b), (xb, ya, z_b)]); cols.append(colour(iy, ix, il, 0.78))
                if not has(iy - 1, ix, il):
                    polys.append([(xa, ya, z_t), (xb, ya, z_t), (xb, ya, z_b), (xa, ya, z_b)]); cols.append(colour(iy, ix, il, 0.62))
                if not has(iy, ix - 1, il) and ix == 0:
                    polys.append([(xa, ya, z_t), (xa, yb, z_t), (xa, yb, z_b), (xa, ya, z_b)]); cols.append(colour(iy, ix, il, 0.78))
                if not has(iy + 1, ix, il) and iy == ny - 1:
                    polys.append([(xa, yb, z_t), (xb, yb, z_t), (xb, yb, z_b), (xa, yb, z_b)]); cols.append(colour(iy, ix, il, 0.62))

    fig = plt.figure(figsize=T["FIG"], facecolor=T["BG"])
    ax = fig.add_axes([0.0, 0.0 if T["name"] == "paper" else 0.02, 0.84, 0.99 if T["name"] == "paper" else 0.90], projection="3d")
    zsat = 0.34 * Lx
    zlim = (Z(zmax) - 0.02 * Lx, zsat + 0.04 * Lx)
    _style3d(ax, (0, Lx), (0, Ly), zlim, (Lx, Ly, (abs(zlim[0]) + zlim[1]) * 0.9), elev=24, azim=-48)
    dts = [0, 0.5, 1.0, 1.4, 2.0]
    ax.set_zticks([Z(d) for d in dts]); ax.set_zticklabels([f"{d:g}" for d in dts])
    ax.set_zlabel("depth (m)" if T["name"] == "paper" else "depth [m]", color=T["MUTED"], fontsize=F(9), labelpad=1)
    pc = Poly3DCollection(polys, facecolors=cols, edgecolors=T["EDGE"], linewidths=0.25)
    pc.set_zorder(1)
    ax.add_collection3d(pc)
    if points is not None:
        ax.scatter(points[:, 0] - x0, points[:, 1] - y0, [Z(0) + 0.01 * Lx] * len(points), marker="^", s=M(80),
                   c="white", edgecolors=T["MARK_EDGE"], linewidths=0.9, depthshade=False, zorder=40)
    satellite_plane(ax, zsat, Lx, Ly, (x0, y0), bm=bm, footprint=(xe, ye, np.isfinite(arr[:, :, 0])),
                    points=points, zorder=50)
    for cx, cy in [(0, 0), (Lx, 0), (Lx, Ly), (0, Ly)]:
        ax.plot([cx, cx], [cy, cy], [Z(0), zsat], color=T["FRAME"], lw=0.6, ls=":", alpha=0.8, zorder=0.5)
    for il in flag_layers:
        ax.text(0.5 * Lx, 0.0, Z(0.5 * (ztop[il] + zbot[il])), f"layer {il + 1}: poorly constrained", color="white",
                fontsize=F(9), ha="center", va="center", zorder=45,
                bbox=dict(boxstyle="round,pad=0.3", fc=T["FLAG"], ec="none", alpha=0.92))

    _header(fig, site, "inverted EC block with cut-away", subtitle)
    cax = fig.add_axes([0.91 if T["name"] == "dark" else 0.81, 0.22, 0.014 if T["name"] == "dark" else 0.02, 0.5], facecolor=T["BG"])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.set_label(f"EC ({T['UNIT']}), log scale" if T["name"] == "paper" else "EC  [mS/m]  (log scale)",
                 color=T["MUTED"], fontsize=F(10))
    cb.set_ticks([2, 5, 10, 20, 50]); cb.set_ticklabels(["2", "5", "10", "20", "50"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(colors=T["MUTED"], labelsize=F(9), length=2)
    cb.outline.set_edgecolor(T["SPINE"])
    for il in range(nl):
        fig.text(0.015 if T["name"] == "paper" else 0.04, (0.86 if T["name"] == "paper" else 0.80) - il * 0.045,
                 _layer_name(il, ztop, bot), color=T["TXT"], fontsize=F(11))
    if T["name"] == "dark":
        foot = ("\u25B2 TDR stations   \u00B7   " if points is not None else "") + \
               ("" if bm is not None else "Satellite plane = placeholder   \u00B7   ") + \
               f"Vertical exaggeration \u00D7{vex:.0f}   \u00B7   deepest layer truncated at {zmax:g} m   \u00B7   light grey = no data"
        fig.text(0.04, 0.02, foot, color=T["MUTED"], fontsize=9)
    _save(fig, out, dpi)
    return fig, vex


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nc", required=True)
    p.add_argument("--site", required=True)
    p.add_argument("--tdr", default=None)
    p.add_argument("--theme", choices=["paper", "dark"], default="paper")
    p.add_argument("--subtitle", default="CMD Mini-Explorer 6L  \u00B7  3-layer model")
    p.add_argument("--flag-layers", type=int, nargs="*", default=[])
    p.add_argument("--vmin", type=float, default=2)
    p.add_argument("--vmax", type=float, default=60)
    p.add_argument("--basemap", choices=["none", "tif", "leafmap", "pnoa"], default="none")
    p.add_argument("--tif", default=None)
    p.add_argument("--outdir", default="figures")
    a = p.parse_args()
    set_theme(a.theme)
    bm = None
    if a.basemap != "none":
        from Majadas_plot_EC_map import load_tif_basemap, resolve_basemap
        _, tif = resolve_basemap(a.basemap, a.tif, xr.open_dataset(a.nc), ".", a.site)
        bm = load_tif_basemap(tif)
    pts = None
    if a.tdr:
        from Majadas_plot_EC_map import load_points
        pts = load_points(a.tdr)[0]
    dpi = 300 if a.theme == "paper" else 200
    exploded_stack(a.nc, a.site, pts, a.subtitle, tuple(a.flag_layers), bm=bm,
                   out=f"{a.outdir}/{a.site}_3D_slices.png", dpi=dpi)
    _, vex = cutaway_block(a.nc, a.site, pts, a.subtitle, tuple(a.flag_layers), a.vmin, a.vmax, bm=bm,
                           out=f"{a.outdir}/{a.site}_3D_block.png", dpi=dpi)
    print(f"saved to {a.outdir} (vertical exaggeration x{vex:.0f})")


if __name__ == "__main__":
    main()
