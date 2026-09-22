# Climate Refugia for Biodiversity and Adaptation Options — Analysis Scripts

**Paper:** Norman, P., Mackey, B., Bhatt, T., and Taygfeld, P. *Climate refugia for biodiversity and adaptation options: a case study in eastern Australia.* Climate Risk Management (in review).

This repository contains the analysis scripts used to produce the habitat-refugia
indices reported in the manuscript for the Northern Rivers region of New South Wales,
Australia (~2.17 Mha of natural vegetation). The workflow is similar to **Figure 1** of the paper:

```
Landsat time series (GEE)          NARCLiM 2.0 climate projections
   |  NDMI + LST composites            |  warming & drying (SSP3-7.0, 2080-2100)
   v                                    v
Per-PCT decile ranking (R)  -->  Current Habitat Refugia Index (CHRI)
                                        |
              +-------------------------+---------------------------+
              |                                                     |
              v                                                     v
Fire-severity validation (R)                     Future-climate vulnerability (R)
(Spearman / Kruskal-Wallis)                      PCHzI and PHRI
              |                                                     |
              +---------------------+-------------------------------+
                                    v
        Community & tenure statistics (exactextractr in R)  -->  Tables 1-4, Figures
```

## Folder structure

| Folder | Script(s) | What it does | Paper reference |
|--------|-----------|--------------|-----------------|
| `01_remote_sensing_GEE/` | `NDMI_time_series.js`, `LST_time_series.js` | Cloud-masked annual composites of the Normalised Difference Moisture Index (5th percentile) and Land Surface Temperature / Brightness Temperature (95th percentile), warm-season windows, with a topographic-radiation shadow mask. Also samples 5,000 random points for the time-series boxplots. | §2.3, Eqs 1-2, Fig 3 |
| `02_decile_classification_R/` | `ndmi_deciles_per_PCT.R`, `thermal_index_deciles_per_PCT.R` | Ranks pixels into deciles (1-10) **within each of the 347 plant community types** for the moisture and thermal indices, using zonal quantiles + `findInterval`. | §2.4, Eq 3 |
| `03_future_climate_vulnerability_R/` | `vulnerability_analysis.R` | Normalises projected warming (T) and drying (P), builds the Projected Climate Hazard Index (PCHzI = Tnorm + Pnorm) and the Projected Habitat Refugia Index (PHRI = CHRInorm x PCHzI). | §2.5, Eqs 4-8 |
| `04_fire_severity_validation_R/` | `Refugia_Max_Severity_Analysis.R` | Computes per-cell maximum fire severity over the 7-year Sentinel-2 FESM record and tests whether higher refugia scores burn at lower severity (Spearman, Kruskal-Wallis, Wilcoxon). | §2.4, Results 3.1, Fig 6 |
| `05_community_statistics_R/` | `Dissolve_PCTs_and_ExactExtract_CSI.R`, `Dissolve_VegForm_and_ExactExtract_CSI.R` | Dissolves PCT / vegetation-form polygons and uses `exactextractr` to compute area-weighted mean/median/min/max/std of CHRI & PCHzI plus the total high-value-refugia area per community. Produces Tables 2 (PCT) and 3 (BVT). | §2.5, Tables 2-3 |
| `06_tenure_analysis_R/` | `refugia_tenure_analysis.R` | Cross-tabulates refugia scores against NSW land tenure to quantify the area of high-value refugia per tenure class. | §2.4, Table 1, Results 3.1 |
| `07_figures_R/` | `box_and_whisker_plots.R` | Builds Figure 3 (annual box-and-whisker plots of LST and NDMI for the 5,000 sampled points). | §2.3, Fig 3 |

## Getting started

1. **GEE scripts** (`01_remote_sensing_GEE/`) run in the [Google Earth Engine](https://earthengine.google.com/)
   Code Editor. Each script expects two user-defined variables to be set in the editor's
   *Assets* / variable panel (see the header comment of each `.js` file):
   - `region` — a polygon FeatureCollection defining the Northern Rivers study area.
   - `RADIATION_ASSET_ID` — an uploaded raster asset of topographically-adjusted incoming
     short-wave radiation (Gallant et al., 2014), resampled to ~30 m, single band `b1`.

   The scripts export GeoTIFFs and a CSV of the 5,000-point time series to your Google Drive.

2. **R scripts** assume you are working from a directory that contains (or can reach) the
   intermediate rasters/vectors produced by the steps above. All file paths in this repo use
   **relative paths** (`base_dir <- "."`); set `base_dir` / `work_dir` to wherever your data
   live before running.

### Expected input files (naming used across scripts)

| File | Produced by | Used by |
|------|-------------|---------|
| `NorthernRivers_NDMI_Allocated_Radiation.tif` | GEE NDMI script | `ndmi_deciles_per_PCT.R` |
| `Mean_Yearly_95th_Percentile_BT_NoEmissivity_Masked.tif` / `..._LST_Radiation_Masked.tif` | GEE LST script | `thermal_index_deciles_per_PCT.R` |
| `PCTID_30m.tif` (raster of the 347 PCT IDs) + `PCTagg.gpkg` / `pct_vegform.gpkg` | NSW vegetation data | decile & community scripts |
| `TempMoist_combined.tif` (= CHRI, sum of NDMI + thermal deciles) | see note below | vulnerability, fire-severity, tenure scripts |
| `tasmax_ssp370_Diff_Annual_2080_2099_clipped.tif`, `pr_ssp370_percent_Annual_2080_2099_clipped.tif` | NARCLiM 2.0 (Di Virgilio et al., 2025) | `vulnerability_analysis.R` |
| FESM severity rasters (7 years, 10 m) | NSW Government Fire Extent & Severity Mapping | `Refugia_Max_Severity_Analysis.R` |
| `Tenure_aggregated.gpkg` | NSW Land Tenure SEED data | `refugia_tenure_analysis.R` |

> **Note on `TempMoist_combined.tif` (the CHRI):** this is the sum of the two per-PCT decile
> rasters (`NDMIdec + LSTdec`, Eq 3). The step that adds these two decile rasters together was
> performed outside the scripts archived here — see **Open questions** below.

## Open questions / items to confirm before publication

These are flagged in-line with `# TODO(verify)` comments in the relevant scripts:

1. **CHRI assembly.** No script in this repo sums the NDMI and thermal decile rasters into
   `TempMoist_combined.tif`. Please confirm how that step was done (GEE / QGIS / R) so it can
   be archived for full reproducibility.
2. **LST seasonality.** The manuscript states warm-season (Oct-Mar) composites, but the LST GEE
   script currently reduces over the full calendar year. Confirm which window was used.
3. **Emissivity correction.** The LST script outputs both an emissivity-corrected LST and a raw
   Brightness Temperature (BT). Eq 2 in the paper is the simple BT conversion — confirm which
   product fed into CHRI.
4. **Radiation shadow threshold.** NDMI uses `< 0.9 MJ/m²/day` (matching the text); the LST
   script uses `< 0.01`. Confirm whether that difference is intentional.
5. **"High-value PHRI" percentile.** `vulnerability_analysis.R` flags high vulnerability at the
   90th percentile, whereas Tables 2-3 and the text use the 95th percentile (PHRI > ~1.15).
   Confirm which threshold is authoritative.
6. **Fire-severity statistics.** The Spearman / Kruskal-Wallis / Wilcoxon tests that produced the
   reported values (rho = -0.13; KW chi-squared = 201320.78) are currently commented out in
   `Refugia_Max_Severity_Analysis.R`. They should be re-enabled for reproducibility.

## Data & software availability

- Remote sensing: Landsat 7 and 8 Collection 2 Level-2 Surface Reflectance (USGS).
- Climate projections: NARCLiM 2.0 CORDEX-CMIP6 Australasia ensemble, SSP3-7.0, 2080-2100
  (Di Virgilio et al., 2025).
- Vegetation: NSW plant community types (PCT) and broad vegetation types (BVT).
- Tenure: NSW Land Tenure SEED dataset.
- Fire severity: NSW Fire Extent & Severity Mapping (Sentinel-2, 10 m), 2017-2023.

R packages used: `terra`, `sf`, `dplyr`, `tidyr`, `readr`, `ggplot2`, `viridis`,
`scales`, `exactextractr`, `tidyverse`, `jsonlite`, `patchwork`.
