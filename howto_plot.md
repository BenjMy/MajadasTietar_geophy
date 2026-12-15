# HOWTO: re-invert the EM surveys and make the EC figures (maps, 3D, paper)

Everything runs from the repo root. CRS of all gridded results: **EPSG:32629** (UTM 29N). The TDR csv is EPSG:25830
(reprojected automatically). Requires `emagpy rioxarray geopandas xarray netcdf4 scipy rasterio pyproj matplotlib`
(and `geoutils`, from which `uBackground` is used for the satellite download).

## 1. Re-invert (Majadas_invert_v2.py)

```bash
python Majadas_invert_v2.py --project Secca      --file MAJ_Secca_merged --window 2 --res 5 10
python Majadas_invert_v2.py --project MULTIWATER --file MAJ_SM_merged    --window 5 --res 10 30
```
Same preprocessing as `MajadasEM_invert.py`, then: HCP0.20 excluded (reads ~half of HCP0.33 in every survey, ratio
1.7-1.9 vs 1.2-1.4 for other neighbouring pairs), L-BFGS-B instead of GPS, 3 layers with fixed interfaces 0.5 / 1.4 m,
start 5/7/40 mS/m, bounds 1-100, no vertical smoothing. RRMSE: Secca 8.9 % -> 2.0 %, MULTIWATER 4.0 %.
Writes to `inverted/<project>/`: `inv_<label>_<project>_EM.csv`, `EC_binned_3d_RES_<res>_o_<label>.nc`
(`EC_binned3d(y,x,layer)`, `alpha_mask`, `depth_top/bottom`), `RRMSE_<label>.txt`. ~2 min per survey.
Known limits: layer 3 (>1.4 m) only partly resolved; MULTIWATER layer 2 sits at the lower bound for ~80 % of cells.

## 2. Satellite background (existing geoutils function)

```bash
python - <<'PY'
from geoutils import uBackground as ub
nc = "inverted/Secca/EC_binned_3d_RES_10_o_CS-LBFGSB-noHCP020.nc"
ds, xd, yd, crs = ub.open_netcdf(nc, crs_fallback="EPSG:32629")      # the .nc stores no CRS
ub.download_background(ub.extent_wgs84(ds, xd, yd, crs), "raw/basemap/Secca_satellite.tif", zoom=19, source="Satellite")
PY
```
`*.tif` is git-ignored. Alternatives built into the plot scripts: `--basemap leafmap` (same downloader, cached in
`raw/basemap/`), `--basemap pnoa` (IGN WMS, layer name untested), `--basemap tif --tif file.tif`.
Check the imagery licence/attribution before publishing.

## 3. Figures

| Script | Output | Notes |
|---|---|---|
| `Majadas_plot_EC_map.py` | EC pixel maps per layer over a basemap | quick look |
| `Majadas_plot_ECa_map.py` | ECa per coil from `prepro/<project>/corDrift_*.DAT` | independent of the inversion |
| `Majadas_fancy_EC.py` | 16:9 dark slide figure | presentations |
| `Majadas_paper_figs.py` | white journal figure: maps (a-c), depth profile (d), distributions (e) | PNG 300 dpi + PDF |
| `Majadas_3D_EC.py` | exploded slice stack and cut-away block with satellite plane | `--theme paper` (default) or `dark` |

```bash
NC=inverted/Secca/EC_binned_3d_RES_10_o_CS-LBFGSB-noHCP020.nc
python Majadas_paper_figs.py --nc $NC --site Secca --project Secca --tdr raw/TDR/Majadas_coord_SWC_sensors.csv --outdir figures/paper
python Majadas_3D_EC.py      --nc $NC --site Secca --tdr raw/TDR/Majadas_coord_SWC_sensors.csv --outdir figures/paper
# with the real satellite image (the 3D planes show a labelled placeholder otherwise):
python Majadas_paper_figs.py --nc $NC --site Secca --project Secca --basemap tif --tif raw/basemap/Secca_satellite.tif --outdir figures/paper
python Majadas_3D_EC.py      --nc $NC --site Secca --basemap tif --tif raw/basemap/Secca_satellite.tif --outdir figures/paper
# MULTIWATER: use its .nc, add --flag-layers 1 to the 3D script (marks the unreliable middle layer)
```
Draft captions and a methods paragraph: `figures/paper/figure_captions.md`.

## 4. Caveats for a manuscript
- Excluding HCP0.20 is a data decision (cause unknown: calibration or ground contact); show the six-coil run as a supplement.
- No uncertainty estimate (e.g. MCMC posterior std) is available for these results.
- Interfaces (0.5, 1.4 m) were chosen from a free-depth test on a subset, not validated against independent data.
