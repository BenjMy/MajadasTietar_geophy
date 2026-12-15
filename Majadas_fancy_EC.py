#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Majadas_fancy_EC.py
===================
Presentation-ready (16:9, dark) figure of an inverted EC dataset:
    3 pixel maps (one colour scale per layer) + depth profile + summary numbers.

Reads the binned NetCDF written by Majadas_invert_v2.py
(EC_binned3d(y, x, layer), alpha_mask, depth_top / depth_bottom on layer_bin).

Examples
--------
python Majadas_fancy_EC.py --nc inverted/Secca/EC_binned_3d_RES_5_o_CS-LBFGSB-noHCP020.nc \
    --site Secca --project Secca --tdr raw/TDR/Majadas_coord_SWC_sensors.csv \
    --rrmse 2.0 --out figures/Secca_EC_slide.png

python Majadas_fancy_EC.py --nc <file>.nc --site MULTIWATER --basemap tif --tif ortho.tif
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle

BG, PANEL, TXT, MUTED, ACCENT = "#0b1020", "#131a2e", "#f2f5fb", "#9aa6c1", "#35d0c0"
CMAP = "viridis"
PROJECT_CRS = "EPSG:32629"
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"]})


def _layer_labels(ds):
    out = []
    for i in range(ds.sizes["layer"]):
        top = float(ds["depth_top"].isel(layer_bin=i))
        bot = float(ds["depth_bottom"].isel(layer_bin=i))
        out.append((top, bot, f"> {top:.1f} m" if not np.isfinite(bot) else f"{top:.1f} – {bot:.1f} m"))
    return out


def _nice_limits(a, lo=2, hi=98):
    v = a[np.isfinite(a)]
    vmin, vmax = np.percentile(v, lo), np.percentile(v, hi)
    if vmax - vmin < 1e-6:
        vmax = vmin + 1
    return float(np.floor(vmin)), float(np.ceil(vmax))


def _scalebar(ax, length, x0, y0, color=TXT):
    ax.plot([x0, x0 + length], [y0, y0], color=color, lw=3, solid_capstyle="butt", zorder=9)
    ax.text(x0 + length / 2, y0 + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]), f"{length:g} m",
            color=color, ha="center", va="bottom", fontsize=9, zorder=9,
            bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none", alpha=0.7))


def fancy_ec_figure(ds, site, var="EC_binned3d", subtitle=None, rrmse=None, polygons=None,
                    points=None, basemap=None, tif=None, local=True, bound_lo=1.0,
                    out_png=None, dpi=200):
    da = ds[var]
    nl = da.sizes["layer"]
    labels = _layer_labels(ds)
    xs, ys = ds.x.values, ds.y.values
    dx, dy = np.abs(np.diff(xs)).mean(), np.abs(np.diff(ys)).mean()
    x0, y0 = (xs.min() - dx / 2, ys.min() - dy / 2) if (local and basemap != "esri") else (0.0, 0.0)
    ext = [xs.min() - dx / 2 - x0, xs.max() + dx / 2 - x0, ys.min() - dy / 2 - y0, ys.max() + dy / 2 - y0]
    pad = 2 * max(dx, dy)
    xlim, ylim = (ext[0] - pad, ext[1] + pad), (ext[2] - pad, ext[3] + pad)

    bm = None
    if basemap == "tif":
        from Majadas_plot_EC_map import load_tif_basemap
        bm = load_tif_basemap(tif)
        bm = bm.assign_coords(x=bm.x - x0, y=bm.y - y0)

    fig = plt.figure(figsize=(13.333, 7.5), facecolor=BG)
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[2.35, 1.0], left=0.045, right=0.975,
                           top=0.800, bottom=0.10, wspace=0.16, hspace=0.38)

    # ---- header
    fig.text(0.045, 0.945, f"{site}  ·  inverted electrical conductivity", color=TXT, fontsize=25,
             fontweight="bold", va="center")
    sub = subtitle or "CMD Mini-Explorer 6L  ·  3-layer cumulative-sensitivity model"
    fig.text(0.045, 0.895, sub, color=MUTED, fontsize=13, va="center")
    if rrmse is not None:
        fig.text(0.975, 0.945, f"data misfit  {rrmse:.1f} %", color=BG, fontsize=13, fontweight="bold",
                 ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc=ACCENT, ec="none"))

    stats = []
    for li in range(nl):
        ax = fig.add_subplot(gs[0, li])
        ax.set_facecolor(PANEL)
        arr = da.isel(layer=li).values.copy()
        if "alpha_mask" in ds:
            arr = np.where(ds["alpha_mask"].isel(layer=li).values > 0, arr, np.nan)
        vmin, vmax = _nice_limits(arr)
        if bm is not None:
            if "band" in bm.dims and bm.sizes["band"] == 1:
                bm.isel(band=0).plot.imshow(ax=ax, cmap="gray", add_colorbar=False)
            else:
                bm.plot.imshow(ax=ax, rgb="band", add_colorbar=False)
        im = ax.imshow(arr, origin="lower", extent=ext, cmap=CMAP, vmin=vmin, vmax=vmax,
                       interpolation="nearest", aspect="equal", zorder=2)
        if polygons is not None:
            pg = polygons.translate(-x0, -y0)
            pg.boundary.plot(ax=ax, color="#ffffff", linewidth=1.0, linestyle=(0, (4, 3)), alpha=0.8, zorder=3)
        if points is not None:
            ax.scatter(points[:, 0] - x0, points[:, 1] - y0, marker="^", s=70, c="white",
                       edgecolors=BG, linewidths=1.2, zorder=6)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        if basemap == "esri":
            import contextily as ctx
            ctx.add_basemap(ax, crs=PROJECT_CRS, source=ctx.providers.Esri.WorldImagery, zorder=1)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        for s in ax.spines.values():
            s.set_edgecolor("#2a3556")
        ax.tick_params(colors=MUTED, labelsize=8, length=3)
        if local and basemap != "esri":
            ax.set_xlabel("x [m]", color=MUTED, fontsize=9)
            ax.set_ylabel("y [m]" if li == 0 else "", color=MUTED, fontsize=9)
        else:
            ax.set_xlabel("Easting [m]", color=MUTED, fontsize=9)
            ax.set_ylabel("Northing [m]" if li == 0 else "", color=MUTED, fontsize=9)
            ax.ticklabel_format(style="plain", useOffset=False)
            ax.tick_params(axis="x", labelrotation=25)
        ax.set_title(f"Layer {li + 1}   ·   {labels[li][2]}", color=TXT, fontsize=15, fontweight="bold", pad=10)
        if li == 0:
            L = 50 if (ext[1] - ext[0]) > 200 else 20
            _scalebar(ax, L, xlim[0] + 0.06 * (xlim[1] - xlim[0]), ylim[0] + 0.05 * (ylim[1] - ylim[0]))
            ax.annotate("N", xy=(0.93, 0.93), xytext=(0.93, 0.80), xycoords="axes fraction",
                        textcoords="axes fraction", color=TXT, ha="center", fontsize=11, fontweight="bold",
                        arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.6), zorder=9)
        # per-layer colour bar
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.16, aspect=28)
        cb.set_label("EC  [mS/m]", color=MUTED, fontsize=9)
        cb.ax.tick_params(colors=MUTED, labelsize=8)
        cb.outline.set_edgecolor("#2a3556")
        v = arr[np.isfinite(arr)]
        frac_lo = float(np.mean(v <= bound_lo + 0.05))
        stats.append(dict(med=np.median(v), p10=np.percentile(v, 10), p90=np.percentile(v, 90),
                          frac_lo=frac_lo, vmin=vmin, vmax=vmax))
        if frac_lo > 0.5:
            ax.text(0.5, 0.5, "poorly constrained\n(at lower bound)", transform=ax.transAxes, ha="center",
                    va="center", color="white", fontsize=11, fontweight="bold", zorder=10,
                    bbox=dict(boxstyle="round,pad=0.5", fc="#b3261e", ec="none", alpha=0.85))

    # ---- depth profile
    axp = fig.add_subplot(gs[1, :2])
    axp.set_facecolor(PANEL)
    zmax = max(2.2, labels[-1][0] + 0.8)
    cols = plt.get_cmap(CMAP)
    allmed = [s["med"] for s in stats]
    norm_min, norm_max = 0, max(max(s["p90"] for s in stats), 10) * 1.08
    for li, (top, bot, lab) in enumerate(labels):
        bot_plot = bot if np.isfinite(bot) else zmax
        s = stats[li]
        axp.add_patch(Rectangle((s["p10"], top), s["p90"] - s["p10"], bot_plot - top,
                                fc=cols((s["med"] - norm_min) / (norm_max - norm_min)), alpha=0.45, ec="none"))
        axp.plot([s["med"], s["med"]], [top, bot_plot], color=cols((s["med"] - norm_min) / (norm_max - norm_min)),
                 lw=5, solid_capstyle="butt")
        axp.text(min(s["med"] + 0.012 * norm_max, norm_max * 0.97), (top + bot_plot) / 2, f"{s['med']:.0f}",
                 color=TXT, fontsize=15, fontweight="bold", va="center")
        if li < nl - 1:
            axp.axhline(bot, color="#2a3556", lw=1, ls=":")
    axp.set_ylim(zmax, 0)
    axp.set_xlim(norm_min, norm_max)
    axp.set_xlabel("EC  [mS/m]   (line = median, band = 10–90 %)", color=MUTED, fontsize=9)
    axp.set_ylabel("depth [m]", color=MUTED, fontsize=9)
    axp.set_title("Typical conductivity with depth", color=TXT, fontsize=13, fontweight="bold", loc="left", pad=8)
    axp.tick_params(colors=MUTED, labelsize=8)
    for s_ in axp.spines.values():
        s_.set_edgecolor("#2a3556")
    axp.text(0.01, 0.05, "deepest layer only partly resolved", transform=axp.transAxes, ha="left",
             color=MUTED, fontsize=8.5, style="italic")

    # ---- take-away cards
    axc = fig.add_subplot(gs[1, 2])
    axc.set_facecolor(BG)
    axc.axis("off")
    ratio = stats[-1]["med"] / max(stats[0]["med"], 0.5)
    cards = [("%.0f×" % ratio, "deep / shallow median EC"),
             ("%d" % int(round(float(np.sum(np.isfinite(da.isel(layer=0).values))))), "grid cells with data"),
             ("%g m" % round(dx, 1), "pixel size")]
    for i, (big, small) in enumerate(cards):
        y = 0.80 - i * 0.34
        axc.add_patch(plt.Rectangle((0, y - 0.13), 1, 0.28, transform=axc.transAxes, fc=PANEL, ec="none"))
        axc.text(0.05, y + 0.01, big, transform=axc.transAxes, color=ACCENT, fontsize=24, fontweight="bold", va="center")
        axc.text(0.42, y + 0.01, small, transform=axc.transAxes, color=TXT, fontsize=11, va="center")
    foot = ("\u25B2 TDR stations   \u00B7   " if points is not None else "") + "Colour scale differs per layer"
    fig.text(0.045, 0.012, foot, color=MUTED, fontsize=9, ha="left")
    if out_png:
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=dpi, facecolor=BG)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nc", required=True)
    p.add_argument("--site", required=True)
    p.add_argument("--project", default=None, help="adds the AOI outline (Secca recommended)")
    p.add_argument("--root", default=".")
    p.add_argument("--tdr", default=None)
    p.add_argument("--rrmse", type=float, default=None)
    p.add_argument("--subtitle", default=None)
    p.add_argument("--basemap", choices=["none", "tif", "esri", "leafmap", "pnoa"], default="none")
    p.add_argument("--tif", default=None)
    p.add_argument("--no-local", action="store_true", help="UTM coordinates instead of metres from the corner")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    ds = xr.open_dataset(a.nc)
    gdf = None
    if a.project:
        import Majadas_utils as MajUtils
        gdf, _, _ = MajUtils.get_project_settings(a.project, Path(a.root))
        gdf = gdf.to_crs(PROJECT_CRS) if gdf is not None else None
    pts = None
    if a.tdr:
        from Majadas_plot_EC_map import load_points
        pts = load_points(a.tdr)[0]
    bm, tif = a.basemap, a.tif
    if bm in ("leafmap", "pnoa"):
        from Majadas_plot_EC_map import resolve_basemap
        bm, tif = resolve_basemap(bm, tif, ds, a.root, a.project or a.site)
    out = a.out or f"figures/{a.site}_EC_slide.png"
    fancy_ec_figure(ds, a.site, subtitle=a.subtitle, rrmse=a.rrmse, polygons=gdf, points=pts,
                    basemap=bm, tif=tif, local=not a.no_local, out_png=out)
    print("saved", out)


if __name__ == "__main__":
    main()
