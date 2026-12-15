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

## 2. Background images

### 2a. Satellite image (existing geoutils function)

The three options below give the same result; pick one. The paper and 3D scripts show a labelled **placeholder** plane
instead of an image if no basemap is requested.

| Option | Flag | Notes |
|---|---|---|
| leafmap (easiest) | `--basemap leafmap` | downloads once, cached as `raw/basemap/<site>_leafmap.tif` |
| existing tif | `--basemap tif --tif raw/basemap/<site>_satellite.tif` | file must exist (`No such file or directory` otherwise) |
| IGN PNOA | `--basemap pnoa` | WMS layer name untested |

To create the tif once (any project, change the `.nc` and the output name):
```bash
python - <<'PY'
from geoutils import uBackground as ub
nc = "inverted/MULTIWATER/EC_binned_3d_RES_10_o_CS-LBFGSB-noHCP020.nc"
ds, xd, yd, crs = ub.open_netcdf(nc, crs_fallback="EPSG:32629")      # the .nc stores no CRS
ub.download_background(ub.extent_wgs84(ds, xd, yd, crs), "raw/basemap/MULTIWATER_satellite.tif", zoom=19, source="Satellite")
PY
```
`*.tif` is git-ignored. Check the imagery licence/attribution before publishing.

### 2b. Thermal (TIR) orthophoto (`--tir`)

Rasters in `raw/TIR/` (git-ignored): `odm_orthophoto_main.tif`, `odm_orthophoto_seca.tif`, `odm_orthophoto_afternoon.tif`.
`Majadas_TIR.py` uses `afternoon` for the MULTIWATER survey and `main` for the tree-masking step in
`Majadas_EC_T_correction.py`. They are read with `geoutils.uTIR.process_TIR_dataset` (plain `rioxarray` if that is not
importable) and reprojected to EPSG:32629.
- `--tir-range 40 70` masks values outside 40-70 (the tree/shadow filter used in `Majadas_TIR.py`); without it the full range is shown.
- Colour scale = 2-98 % percentile inside the model footprint. `--tir-label` changes the colorbar text (default `Surface temperature (°C)`).
- Check that the raster is really in °C: the range filter assumes it, while `Majadas_TIR.py` labels the axis K.

## 3. Figures

| Script | Output | Notes |
|---|---|---|
| `Majadas_plot_EC_map.py` | EC pixel maps per layer over a basemap | quick look; default basemap `esri` |
| `Majadas_plot_ECa_map.py` | ECa per coil from `prepro/<project>/corDrift_*.DAT` | independent of the inversion |
| `Majadas_fancy_EC.py` | 16:9 dark slide figure | presentations |
| `Majadas_paper_figs.py` | white journal figure: EC maps (a-c), optional TIR map (d), depth profile, distributions; **plus** the 3D slices and block | PNG 450 dpi |
| `Majadas_3D_EC.py` | exploded slice stack and cut-away block, satellite plane (+ optional TIR plane) | `--theme paper` (default) or `dark` |

### Options of `Majadas_paper_figs.py`

| Flag | Effect |
|---|---|
| `--nc`, `--site` | required: binned EC NetCDF and site name (used in file names) |
| `--project` | adds the AOI outline (needs `emagpy`) |
| `--tdr <csv>` | TDR stations (white triangles) |
| `--basemap tif\|leafmap\|pnoa` + `--tif` | satellite image under the maps and on the 3D plane |
| `--em-points` / `--em-csv <csv>` | collected EM locations (magenta dots) on the EC maps and 3D satellite plane; default csv is `inv_<label>_<site>_EM.csv` next to the `.nc`. Not drawn on TIR. |
| `--tir <tif>` `--tir-range LO HI` `--tir-label` | TIR panel in the maps figure and a TIR plane above the satellite plane in 3D |
| `--flag-layers N ...` | 3D: marks layers (0-based) as "poorly constrained" |
| `--vmin`, `--vmax`, `--subtitle` | 3D block colour scale (default 2-60 mS/m) and dark-theme subtitle |
| `--dpi N` | PNG resolution (default 450) |
| `--plane-res N` | 3D: cells along x of the satellite / TIR planes (default 220; raise for a sharper image, slower) |
| `--smc` | also converts EC to volumetric water content (`geoutils.uEM.apply_wunderlich_to_model`, as in `Majadas_EC_to_SMC.py`) and writes `<site>_Fig_SMC.png` (same layout, blue scale, % units) and `<site>_SMC.nc` |
| `--clay`, `--porosity`, `--water-ec` | `--smc` parameters; defaults 10 %, 0.4, 0.5 (the values in `Majadas_EC_to_SMC.py`) |
| `--no-3d` | maps figure only |
| `--outdir` | output folder (default `figures_paper`) |

Outputs: `<site>_Fig_maps`, `<site>_3D_slices`, `<site>_3D_block` (`.png`, 450 dpi by default).
`Majadas_3D_EC.py` takes the same `--tdr --basemap --tif --em-points --em-csv --tir --tir-range --tir-label --flag-layers`
plus `--theme`, `--dpi`, `--plane-res`.

SMC conversion: the maps figure shows the model's SMC (%), with the TDR stations and EM points on it if requested. The
pressure-head (Van Genuchten) and Gaussian-ensemble parts of `Majadas_EC_to_SMC.py` are not in the pipeline yet; the
3D figures are EC only.

### Examples

```bash
# Secca: everything
python Majadas_paper_figs.py --nc inverted/Secca/EC_binned_3d_RES_10_o_CS-LBFGSB-noHCP020.nc --site Secca --project Secca \
    --tdr raw/TDR/Majadas_coord_SWC_sensors.csv --outdir figures/paper \
    --basemap tif --tif raw/basemap/Secca_satellite.tif --em-points \
    --tir raw/TIR/odm_orthophoto_seca.tif --tir-range 40 70

# MULTIWATER: its own .nc, satellite via leafmap, afternoon TIR, layer 2 flagged (0-based index 1)
python Majadas_paper_figs.py --nc inverted/MULTIWATER/EC_binned_3d_RES_10_o_CS-LBFGSB-noHCP020.nc --site MULTIWATER --project MULTIWATER \
    --tdr raw/TDR/Majadas_coord_SWC_sensors.csv --outdir figures/paper \
    --basemap leafmap --em-points --tir raw/TIR/odm_orthophoto_afternoon.tif --tir-range 40 70 --flag-layers 1

# minimal (placeholder plane, no overlays)
python Majadas_paper_figs.py --nc $NC --site Secca --project Secca --outdir figures/paper
```
Draft captions and a methods paragraph: `figures/paper/figure_captions.md`.

### Troubleshooting
- `No such file or directory: raw/basemap/..._satellite.tif`: create it (2a) or use `--basemap leafmap`.
- `ModuleNotFoundError: emagpy / geoutils / uEM`: activate the environment that has them (needed by `--project`, `--tdr`, `--em-points`, `--tir`).
- `inv_<label>_<site>_EM.csv` not found: the `.nc` name must contain `_o_<label>`; otherwise pass `--em-csv`.
- Which `.nc`? `RES_10` is the 10 m grid used for the paper figures; `RES_5` / `RES_30` are the other resolutions from step 1.

## 4. Caveats for a manuscript
- Excluding HCP0.20 is a data decision (cause unknown: calibration or ground contact); show the six-coil run as a supplement.
- No uncertainty estimate (e.g. MCMC posterior std) is available for these results.
- Interfaces (0.5, 1.4 m) were chosen from a free-depth test on a subset, not validated against independent data.
