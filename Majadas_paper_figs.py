#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Majadas_paper_figs.py
=====================
Journal-style (white, 7.2 in double-column) multi-panel figure of an inverted EC dataset:

    (a)-(c) pixel maps, one colour scale per layer     (d) depth profile     (e) EC distributions

Outputs PNG (300 dpi) and a vector PDF with embedded fonts. No titles inside the figure: use the captions
in figure_captions.md. Layer identity uses the colour-blind-safe Okabe-Ito palette; EC uses viridis.

Examples
--------
python Majadas_paper_figs.py --nc inverted/Secca/EC_binned_3d_RES_10_o_CS-LBFGSB-noHCP020.nc --site Secca \
    --project Secca --tdr raw/TDR/Majadas_coord_SWC_sensors.csv --outdir figures_paper
python Majadas_paper_figs.py ... --basemap pnoa          # satellite image under the maps (or leafmap / tif)
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle

INK, MUTED, GRID, PANEL = "#1f2430", "#4d5568", "#e3e6ec", "#eceff3"
LAYER_COL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]          # Okabe-Ito
PROJECT_CRS = "EPSG:32629"
UNIT = r"mS m$^{-1}$"
plt.rcParams.update({
    "font.family": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def layer_labels(ds):
    out = []
    for i in range(ds.sizes["layer"]):
        top, bot = float(ds["depth_top"].isel(layer_bin=i)), float(ds["depth_bottom"].isel(layer_bin=i))
        out.append((top, bot, f"{top:.1f}\u2013{bot:.1f} m" if np.isfinite(bot) else f">{top:.1f} m"))
    return out


def nice_limits(a):
    v = a[np.isfinite(a)]
    lo, hi = np.floor(np.percentile(v, 2)), np.ceil(np.percentile(v, 98))
    return float(lo), float(hi if hi - lo >= 1 else lo + 1)


def scalebar(ax, L, xlim, ylim):
    x0 = xlim[0] + 0.06 * (xlim[1] - xlim[0])
    y0 = ylim[0] + 0.06 * (ylim[1] - ylim[0])
    ax.plot([x0, x0 + L], [y0, y0], color=INK, lw=1.8, solid_capstyle="butt", zorder=9)
    ax.text(x0 + L / 2, y0 + 0.025 * (ylim[1] - ylim[0]), f"{L:g} m", ha="center", va="bottom", fontsize=6.5,
            zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def paper_figure(ds, site, var="EC_binned3d", polygons=None, points=None, bm=None, bound_lo=1.0,
                 out_png=None, dpi=300):
    da = ds[var]
    nl = da.sizes["layer"]
    labels = layer_labels(ds)
    xs, ys = ds.x.values, ds.y.values
    dx, dy = np.abs(np.diff(xs)).mean(), np.abs(np.diff(ys)).mean()
    x0, y0 = xs.min() - dx / 2, ys.min() - dy / 2
    ext = [xs.min() - dx / 2 - x0, xs.max() + dx / 2 - x0, ys.min() - dy / 2 - y0, ys.max() + dy / 2 - y0]
    pad = 2 * max(dx, dy)
    xlim, ylim = (ext[0] - pad, ext[1] + pad), (ext[2] - pad, ext[3] + pad)
    if bm is not None:
        bm = bm.assign_coords(x=bm.x - x0, y=bm.y - y0)

    fig = plt.figure(figsize=(7.2, 5.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.05)
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.6, 1.0])
    stats, arrs = [], []
    for li in range(nl):
        ax = fig.add_subplot(gs[0, li])
        a = da.isel(layer=li).values.copy()
        if "alpha_mask" in ds:
            a = np.where(ds["alpha_mask"].isel(layer=li).values > 0, a, np.nan)
        arrs.append(a)
        vmin, vmax = nice_limits(a)
        ax.set_facecolor(PANEL)
        if bm is not None:
            if "band" in bm.dims and bm.sizes["band"] == 1:
                bm.isel(band=0).plot.imshow(ax=ax, cmap="gray", add_colorbar=False)
            else:
                bm.plot.imshow(ax=ax, rgb="band", add_colorbar=False)
        im = ax.imshow(a, origin="lower", extent=ext, cmap="viridis", vmin=vmin, vmax=vmax,
                       interpolation="nearest", aspect="equal", zorder=2)
        if polygons is not None:
            polygons.translate(-x0, -y0).boundary.plot(ax=ax, color=INK, linewidth=0.7, linestyle=(0, (4, 3)), zorder=3)
        if points is not None:
            ax.scatter(points[:, 0] - x0, points[:, 1] - y0, marker="^", s=26, c="white", edgecolors=INK,
                       linewidths=0.8, zorder=6, label="TDR stations" if li == 0 else None)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)" if li == 0 else "")
        ax.tick_params(length=2.5, width=0.5)
        ax.text(0.0, 1.03, f"({'abcdefgh'[li]})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
        ax.text(0.14, 1.03, f"Layer {li + 1}: {labels[li][2]}", transform=ax.transAxes, fontsize=7.5, ha="left", va="bottom")
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.07, pad=0.03, aspect=24)
        cb.set_label(f"EC ({UNIT})", fontsize=7)
        cb.ax.tick_params(labelsize=6.5, length=2, width=0.5)
        cb.outline.set_linewidth(0.5)
        v = a[np.isfinite(a)]
        frac_lo = float(np.mean(v <= bound_lo + 0.05))
        stats.append(dict(med=np.median(v), p10=np.percentile(v, 10), p90=np.percentile(v, 90), frac_lo=frac_lo, v=v))
        if frac_lo > 0.5:
            ax.text(0.5, 0.5, "poorly constrained\n(at lower bound)", transform=ax.transAxes, ha="center", va="center",
                    color="white", fontsize=6.5, fontweight="bold", zorder=10,
                    bbox=dict(boxstyle="round,pad=0.35", fc="#c62828", ec="none", alpha=0.9))
        if li == 0:
            scalebar(ax, 50 if (ext[1] - ext[0]) > 200 else 20, xlim, ylim)
            ax.annotate("N", xy=(0.93, 0.95), xytext=(0.93, 0.80), xycoords="axes fraction", textcoords="axes fraction",
                        ha="center", fontsize=7, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0), zorder=9)
            if points is not None:
                ax.legend(loc="upper left", fontsize=6, frameon=True, framealpha=0.9, edgecolor="none", handletextpad=0.2,
                          borderpad=0.25, bbox_to_anchor=(0.0, 1.0))

    # (d) depth profile
    axp = fig.add_subplot(gs[1, 0])
    zmax = max(2.2, labels[-1][0] + 0.8)
    xmax = max(max(s["p90"] for s in stats), 10) * 1.12
    for li, (top, bot, lab) in enumerate(labels):
        b = bot if np.isfinite(bot) else zmax
        s = stats[li]
        axp.add_patch(Rectangle((s["p10"], top), s["p90"] - s["p10"], b - top, fc=(*mcolors.to_rgb(LAYER_COL[li]), 0.22),
                                ec=(*mcolors.to_rgb(LAYER_COL[li]), 0.55), lw=0, hatch="////" if not np.isfinite(bot) else None))
        axp.plot([s["med"], s["med"]], [top, b], color=LAYER_COL[li], lw=2.2, solid_capstyle="butt")
        axp.text(min(s["med"] + 0.02 * xmax, xmax * 0.97), (top + b) / 2, f"{s['med']:.0f}", fontsize=7.5,
                 fontweight="bold", color=INK, va="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        if li < nl - 1:
            axp.axhline(bot, color=GRID, lw=0.8, ls=":")
    axp.set_ylim(zmax, 0); axp.set_xlim(0, xmax)
    axp.set_xlabel(f"EC ({UNIT})"); axp.set_ylabel("Depth (m)")
    axp.tick_params(length=2.5, width=0.5)
    axp.text(0.0, 1.03, "(d)", transform=axp.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    axp.text(0.15, 1.03, "Median and 10\u201390 % range", transform=axp.transAxes, fontsize=7, ha="left", va="bottom")
    axp.text(0.03, 0.03, "hatched: not fully resolved", transform=axp.transAxes, fontsize=5.8, ha="left", color=MUTED, style="italic")

    # (e) distributions
    axh = fig.add_subplot(gs[1, 1:])
    allv = np.concatenate([s["v"] for s in stats])
    bins = np.logspace(np.log10(max(0.9, allv.min() * 0.9)), np.log10(allv.max() * 1.1), 36)
    for li, s in enumerate(stats):
        axh.hist(s["v"], bins=bins, histtype="stepfilled", color=LAYER_COL[li], alpha=0.30, lw=0)
        axh.hist(s["v"], bins=bins, histtype="step", color=LAYER_COL[li], lw=1.2, label=f"Layer {li + 1} ({labels[li][2]})")
    axh.set_xscale("log")
    axh.set_xticks([1, 2, 5, 10, 20, 50]); axh.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    axh.set_xlabel(f"EC ({UNIT})"); axh.set_ylabel(f"Number of {dx:g} m cells")
    axh.tick_params(length=2.5, width=0.5)
    axh.legend(fontsize=6.3, frameon=False, loc="upper left")
    axh.text(0.0, 1.03, "(e)", transform=axh.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    axh.text(0.06, 1.03, "Distribution of cell values", transform=axh.transAxes, fontsize=7, ha="left", va="bottom")
    for a_ in (axp, axh):
        a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)

    if out_png:
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(str(Path(out_png).with_suffix(".pdf")), bbox_inches="tight", pad_inches=0.03)
    return fig, stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nc", required=True)
    p.add_argument("--site", required=True)
    p.add_argument("--project", default=None, help="adds the AOI outline (Secca)")
    p.add_argument("--root", default=".")
    p.add_argument("--tdr", default=None)
    p.add_argument("--basemap", choices=["none", "tif", "leafmap", "pnoa"], default="none")
    p.add_argument("--tif", default=None)
    p.add_argument("--outdir", default="figures_paper")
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
    bm = None
    if a.basemap != "none":
        from Majadas_plot_EC_map import load_tif_basemap, resolve_basemap
        _, tif = resolve_basemap(a.basemap, a.tif, ds, a.root, a.site)
        bm = load_tif_basemap(tif)
    out = f"{a.outdir}/{a.site}_Fig_maps.png"
    _, st = paper_figure(ds, a.site, polygons=gdf, points=pts, bm=bm, out_png=out)
    print("saved", out)
    for i, s in enumerate(st):
        print(f"  layer {i + 1}: median {s['med']:.1f}, p10-p90 {s['p10']:.1f}-{s['p90']:.1f} {UNIT}, at lower bound {100 * s['frac_lo']:.0f} %")


if __name__ == "__main__":
    main()
