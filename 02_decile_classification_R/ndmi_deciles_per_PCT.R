# ============================================================================
# NDMI DECILE CLASSIFICATION PER PLANT COMMUNITY TYPE (PCT)
# ---------------------------------------------------------------------------
# Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
#        (Climate Risk Management). See Section 2.4 and Equation 3.
#
# PURPOSE
#   Ranks the moisture index (NDMI) into deciles (1-10) WITHIN each of the 347
#   plant community types, so that "wet" is defined relative to the same PCT
#   rather than by an absolute threshold. This produces NDMIdec in:
#       CHRI = NDMIdec + LSTdec                                   [Equation 3]
#
# METHOD
#   * Zonal quantiles (0, 0.1 ... 1.0) of the NDMI raster are computed for each
#     PCT using terra::zonal(). These become the per-PCT bin breaks.
#   * The raster is then classified block-by-block with lapp() + findInterval(),
#     which keeps memory use low on large rasters.
#
# INPUTS (relative paths — set base_dir to your data location):
#   * PCTID_30m.tif  : raster of the 347 PCT IDs at 30 m.
#   * NorthernRivers_NDMI_Allocated_Radiation_warped_clipped.tif
#                      : whole-period mean NDMI from the GEE script (shaded
#                        pixels = -999).
# OUTPUT:
#   * NDMI_Deciles_Chunked_PCTID.tif  (values 1-10; higher = wetter within PCT)
# ============================================================================

library(terra)

# --- Configuration -----------------------------------------------------------
base_dir <- "."

veg_r  <- rast(file.path(base_dir, "PCTID_30m.tif"))
ndmi_r <- rast(file.path(base_dir, "NorthernRivers_NDMI_Allocated_Radiation_warped_clipped.tif"))

# --- STEP 1: Calculate per-PCT quantile thresholds ---------------------------
print("Calculating zonal stats...")
q_stats <- zonal(ndmi_r, veg_r, fun = function(x) {
  quantile(x, probs = seq(0, 1, 0.1), na.rm = TRUE)
})

# Convert the stats to a matrix for fast lookup: rows = PCT ID, cols = breaks.
threshold_matrix <- as.matrix(q_stats[, -1])
rownames(threshold_matrix) <- q_stats[, 1]

# --- STEP 2: The chunked classification function -----------------------------
classify_block <- function(v, n) {
  out <- rep(NA, length(v))                 # v = PCT ID band, n = NDMI band

  present_veg <- unique(na.omit(v))         # PCTs actually present in this block

  for (veg_id in present_veg) {
    idx       <- which(v == veg_id)         # pixels of this PCT in the block
    valid_idx <- idx[which(!is.na(n[idx]))] # drop NDMI no-data pixels

    if (length(valid_idx) > 0) {
      breaks <- threshold_matrix[as.character(veg_id), ]
      bins   <- findInterval(n[valid_idx], breaks, all.inside = TRUE)
      out[valid_idx] <- bins                # 1 = driest decile ... 10 = wettest
    }
  }
  return(out)
}

# --- STEP 3: Execute (block-by-block to save memory) -------------------------
print("Starting classification...")
final_raster <- lapp(sds(list(veg_r, ndmi_r)), fun = classify_block,
                     filename = file.path(base_dir, "NDMI_Deciles_Chunked_PCTID.tif"),
                     overwrite = TRUE)

print("Done!")
plot(final_raster, main = "NDMI Deciles by PCT")

# NOTE: The CHRI (TempMoist_combined.tif) is the SUM of this NDMI decile raster
# and the thermal-index decile raster (see thermal_index_deciles_per_PCT.R).
# That summation step was performed outside these scripts — see README, Open Q1.
