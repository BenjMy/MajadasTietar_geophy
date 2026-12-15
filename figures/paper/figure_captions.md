# Figure captions (draft) and methods note

Figures are 7.2 in wide (double column), PNG at 300 dpi plus vector PDF with embedded fonts.
EC is plotted in mS m^-1 with the viridis colour map; layer identity uses the colour-blind-safe Okabe-Ito palette.

## Methods note (to adapt)

Apparent electrical conductivity (ECa) was measured with a CMD Mini-Explorer 6L (horizontal coplanar configuration,
coil separations 0.20-1.50 m) and georeferenced with GPS (UTM 29N, EPSG:32629). Data were smoothed with a rolling mean,
range- and percentile-filtered (2-98 %), and corrected for instrument drift. ECa was inverted point by point with the
cumulative-sensitivity forward model and the L-BFGS-B optimiser (EMagPy), using a three-layer model with fixed
interfaces at 0.5 and 1.4 m, starting values of 5, 7 and 40 mS m^-1, and bounds of 1-100 mS m^-1, without vertical
smoothing. The 0.20 m coil was excluded because it read systematically about half of the 0.33 m coil in all surveys
(ratio 1.7-1.9, against 1.2-1.4 for the other neighbouring coil pairs), which the layered model could not reproduce.
With this coil excluded the mean relative root-mean-square misfit (RRMSE) fell from 8.9 % to 2.0 % at Secca (4.0 % at
MULTIWATER). Layer values were gridded to 10 m cells (median per cell).

## Figure 1 - Secca (maps, `Secca_Fig_maps`)

**Inverted electrical conductivity (EC) of the Secca plot.** (a-c) Gridded EC (10 m cells) of the three model layers
(0-0.5 m, 0.5-1.4 m, >1.4 m); each panel has its own colour scale. Triangles: TDR stations; dashed line: plot
boundary; grey: no data. (d) Median (line) and 10-90 % range (band) of EC per layer; the deepest layer (hatched) is only
partly resolved by the longest coil (1.5 m). (e) Distribution of cell values per layer. Mean misfit RRMSE = 2.0 %.

## Figure 2 - MULTIWATER (maps, `MULTIWATER_Fig_maps`)

**As Figure 1, for the MULTIWATER survey.** The middle layer (b) is poorly constrained: 81 % of its cells are at the
lower bound (1 mS m^-1) of the inversion, so it should not be interpreted. Mean misfit RRMSE = 4.0 %.

## Figure 3 - Exploded stack (`*_3D_slices`)

**Layer-by-layer view of the inverted EC.** The three horizontal slices are separated vertically for display (spacing
is schematic); each has its own colour scale. The top plane shows the satellite image of the site [placeholder in this
draft: replace by running with `--basemap pnoa|leafmap|tif`; imagery credit to be added]. Triangles: TDR stations.

## Figure 4 - Cut-away block (`*_3D_block`)

**Three-dimensional EC block with a stepped cut-away.** The cut exposes the horizontal surface of each layer and two
orthogonal vertical sections. A single logarithmic colour scale is used for all layers. Depth is vertically exaggerated
(x41 for Secca, x80 for MULTIWATER); the vertical axis shows true depth, and the deepest layer is truncated at 2.2 m
for display. Light grey: cells without data. The plane above the block is the satellite image of the site [placeholder].

## Points a reviewer is likely to raise

- Excluding the 0.20 m coil is a data decision; the cause of its bias (calibration or ground contact) is not established.
  A sensitivity test with all six coils (RRMSE about 9 %, top layer at the lower bound) can be shown in a supplement.
- The deepest layer is a half-space below 1.4 m constrained mainly by the 1.03 and 1.50 m coils.
- The fixed interfaces (0.5 and 1.4 m) were chosen from a free-depth test on a subset; no formal uncertainty
  (e.g. posterior std from MCMC) is available for these results.
- The MULTIWATER middle layer is at the inversion bound for most cells.
