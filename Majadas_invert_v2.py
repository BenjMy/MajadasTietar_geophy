#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Majadas_invert_v2.py
====================
Re-inversion of the CMD Mini-Explorer 6L surveys with a setup that actually fits the data.

What changed w.r.t. MajadasEM_invert.py (and why)
-------------------------------------------------
1. HCP0.20 is excluded (--drop-coils 0). In every survey (Secca, MULTIWATER, Sinnika) it reads about
   half of HCP0.33 (ratio 1.7-1.9, whereas the other neighbouring coil pairs give 1.2-1.4). A layered CS
   model cannot reproduce that, so the top layer was driven to its lower bound (1 mS/m) and RRMSE
   stayed at ~9 %. Without HCP0.20 RRMSE drops to ~2 %.
2. L-BFGS-B instead of GPS. The GPS runs returned values stuck on a coarse lattice (1, 5.125, 38.125)
   and the "no_fixed_conds" run never moved from its start (all ~3 mS/m).
3. Fixed interfaces (default 0.5 and 1.4 m), start model from the data (5, 7, 40 mS/m), no vertical
   smoothing (alpha = 0; alpha > 0 dominates the data term and raises RRMSE to 4-20 %).
Everything else (import, rolling mean, range / percentile filters, drift correction) is identical to the repo.

Outputs (in the same format as the existing files)
    inverted/<project>/inv_<label>_<project>_EM.csv            x, y, layer1.., depth1..
    inverted/<project>/EC_binned_3d_RES_<res>_o_<label>.nc      EC_binned3d(y, x, layer), alpha_mask
    inverted/<project>/RRMSE_<label>.txt

Example
-------
python Majadas_invert_v2.py --project Secca --file MAJ_Secca_merged --window 2 --res 5 10
python Majadas_invert_v2.py --project MULTIWATER --file MAJ_SM_merged --window 5 --res 10 30
"""
import argparse
import contextlib
import io
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import binned_statistic_2d

import matplotlib
matplotlib.use("Agg")
from emagpy import Problem

warnings.filterwarnings("ignore")
CRS = "EPSG:32629"


def preprocess(root, project, filename, window):
    """Identical to MajadasEM_invert.py (import -> rolling mean -> filters -> drift correction)."""
    k = Problem()
    with contextlib.redirect_stdout(io.StringIO()):
        k.importGF(fnameHi=f"{root}/prepro/{project}/{filename}.DAT",
                   device="CMD Mini-Explorer 6L", hx=0, calib="F-0m")
        k.convertFromCoord(targetProjection=CRS)
        k.rollingMean(window=window)
        k.filterRange(0, 50)
        k.filterPercentile(qmin=2, qmax=98)
        k.driftCorrection(radius=2, apply=True)
    return k


def drop_coils(k, idx):
    s = k.surveys[0]
    for i in sorted(idx, reverse=True):
        s.removeCoil(i)
    k.coils, k.cspacing, k.cpos, k.freqs, k.hx = s.coils, s.cspacing, s.cpos, s.freqs, s.hx
    return k


def invert_chunked(k, depths, conds0, bounds, chunk=3000):
    """Per-point inversion (independent soundings), done in chunks to show progress."""
    nl = len(conds0)
    df_all = k.surveys[0].df.reset_index(drop=True)
    models, mis = [], []
    t0 = time.time()
    for a in range(0, len(df_all), chunk):
        k.surveys[0].df = df_all.iloc[a:a + chunk].reset_index(drop=True)
        k.setInit(conds0=np.array(conds0, float), depths0=np.array(depths, float),
                  fixedDepths=[True] * (nl - 1), fixedConds=[False] * nl)
        with contextlib.redirect_stdout(io.StringIO()):
            k.invert(forwardModel="CS", method="L-BFGS-B", regularization="l2",
                     alpha=0.0, beta=0.0, bnds=[tuple(bounds)] * nl, njobs=1)
        models.append(np.asarray(k.models[0]))
        mis.append(np.asarray(k.misfits[0]))
        print(f"  {min(a + chunk, len(df_all))}/{len(df_all)} points  ({time.time() - t0:.0f} s)", flush=True)
    k.surveys[0].df = df_all
    return np.vstack(models), np.concatenate(mis), df_all


def bin_to_nc(sig, xy, depths, res, out_nc):
    """Median EC per res x res cell -> EC_binned3d(y, x, layer) + alpha_mask, same layout as the repo files."""
    nl = sig.shape[1]
    x, y = xy[:, 0], xy[:, 1]
    xe = np.arange(x.min() - res / 2, x.max() + res, res)
    ye = np.arange(y.min() - res / 2, y.max() + res, res)
    layers = [binned_statistic_2d(x, y, sig[:, i], "median", bins=[xe, ye]).statistic.T for i in range(nl)]
    cnt = binned_statistic_2d(x, y, None, "count", bins=[xe, ye]).statistic.T
    arr = np.stack(layers, -1)
    top = np.r_[0.0, depths]
    bot = np.r_[depths, np.inf]
    ds = xr.Dataset(
        {"EC_binned3d": (("y", "x", "layer"), arr, {"units": "mS/m", "description": "median EC per cell"}),
         "alpha_mask": (("y", "x", "layer"), np.repeat((cnt > 0)[..., None], nl, -1).astype(float)),
         "n_points": (("y", "x"), cnt)},
        coords={"y": ye[:-1] + res / 2, "x": xe[:-1] + res / 2, "layer": np.arange(nl),
                "layer_bin": np.arange(nl),
                "depth_top": ("layer_bin", top), "depth_bottom": ("layer_bin", bot),
                "depth_mid": ("layer_bin", np.where(np.isfinite(bot), (top + bot) / 2, top + 0.5))})
    ds.attrs["crs"] = CRS
    ds.to_netcdf(out_nc)
    return ds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True)
    p.add_argument("--file", required=True, help="name in prepro/<project>/ without .DAT")
    p.add_argument("--window", type=int, required=True, help="rolling mean window (Secca 2, MULTIWATER 5)")
    p.add_argument("--root", default=".")
    p.add_argument("--drop-coils", type=int, nargs="*", default=[0])
    p.add_argument("--depths", type=float, nargs="+", default=[0.5, 1.4], help="fixed interface depths [m]")
    p.add_argument("--conds0", type=float, nargs="+", default=[5, 7, 40], help="start model, one per layer")
    p.add_argument("--bounds", type=float, nargs=2, default=[1, 100])
    p.add_argument("--res", type=float, nargs="+", default=[10], help="pixel size(s) of the binned output [m]")
    p.add_argument("--label", default="CS-LBFGSB-noHCP020")
    a = p.parse_args()
    assert len(a.conds0) == len(a.depths) + 1, "need len(conds0) == len(depths) + 1"

    root = Path(a.root)
    out = root / "inverted" / a.project
    out.mkdir(parents=True, exist_ok=True)

    k = preprocess(root, a.project, a.file, a.window)
    print(f"{len(k.surveys[0].df)} points; coils {k.coils}")
    drop_coils(k, a.drop_coils)
    print("coils used:", k.coils)
    sig, mis, df = invert_chunked(k, a.depths, a.conds0, a.bounds)

    nl = sig.shape[1]
    xy = df[["x", "y"]].values
    csv = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1],
                        **{f"layer{i + 1}": sig[:, i] for i in range(nl)},
                        **{f"depth{i + 1}": a.depths[i] for i in range(nl - 1)}})
    csv.to_csv(out / f"inv_{a.label}_{a.project}_EM.csv", index=False)
    with open(out / f"RRMSE_{a.label}.txt", "w") as f:
        f.write(f"{a.label}: RRMSE mean {mis.mean():.2f} % median {np.median(mis):.2f} % "
                f"p95 {np.percentile(mis, 95):.2f} %; coils {k.coils}; depths {a.depths}; bounds {a.bounds}\n")
    print(f"RRMSE mean {mis.mean():.2f} %, median {np.median(mis):.2f} %, p95 {np.percentile(mis, 95):.2f} %")
    for q in range(nl):
        print(f"  layer {q + 1}: median {np.median(sig[:, q]):.1f}  p5-p95 {np.percentile(sig[:, q], 5):.1f}-"
              f"{np.percentile(sig[:, q], 95):.1f} mS/m; at lower bound: {100 * np.mean(sig[:, q] <= a.bounds[0] + 1e-6):.1f} %")
    for r in a.res:
        nc = out / f"EC_binned_3d_RES_{r:g}_o_{a.label}.nc"
        bin_to_nc(sig, xy, np.array(a.depths), r, nc)
        print("saved", nc)


if __name__ == "__main__":
    main()
