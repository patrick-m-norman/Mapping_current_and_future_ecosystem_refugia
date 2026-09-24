# ============================================================================
# THERMAL-INDEX DECILE CLASSIFICATION PER PLANT COMMUNITY TYPE (PCT)
# ---------------------------------------------------------------------------
# Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
#        (Climate Risk Management). See Section 2.4 and Equation 3.
#
# PURPOSE
#   Ranks the thermal index into deciles (1-10) WITHIN each of the 347 plant
#   community types, so that "cool" is defined relative to the same PCT rather
#   than by an absolute threshold. This produces LSTdec in:
#       CHRI = NDMIdec + LSTdec                                   [Equation 3]
#
#   Two thermal products from the GEE script are classified (see that script's
#   header for the emissivity question):
#     * raw brightness temperature (BT_NoEm)  -> Deciles_NoEmissivity.tif
#     * emissivity-corrected LST              -> Deciles_LST_Radiation.tif
#
# METHOD
#   Identical approach to ndmi_deciles_per_PCT.R: per-PCT zonal quantiles become
#   bin breaks, then block-by-block classification with lapp() + findInterval().
#
# INPUTS (relative paths — set base_dir to your data location):
#   * PCTID_30m.tif  : raster of the 347 PCT IDs at 30 m.
#   * Mean_Yearly_95th_Percentile_BT_NoEmissivity_Masked_warped_clipped.tif
#   * Mean_Yearly_95th_Percentile_LST_Radiation_Masked_warped_clipped.tif
# OUTPUTS:
#   * Deciles_NoEmissivity.tif  (1 = warmest decile ... 10 = coolest, within PCT)
#   * Deciles_LST_Radiation.tif
# ============================================================================

library(terra)

# --- Configuration -----------------------------------------------------------
base_dir <- "." 

veg_r <- rast(file.path(base_dir, "PCTID_30m.tif"))

# The two thermal-index inputs to classify (both are per-PCT decile candidates).
thermal_input_1 <- file.path(base_dir, "Mean_Yearly_95th_Percentile_BT_NoEmissivity_Masked_warped_clipped.tif")
thermal_input_2 <- file.path(base_dir, "Mean_Yearly_95th_Percentile_LST_Radiation_Masked_warped_clipped.tif")

output_name_1 <- file.path(base_dir, "Deciles_NoEmissivity.tif")
output_name_2 <- file.path(base_dir, "Deciles_LST_Radiation.tif")

# --- The processing function -------------------------------------------------
run_index_classification <- function(veg_raster, index_raster, output_filename) {

  print(paste("--- Processing:", index_raster, "---"))

  # STEP A: per-PCT quantile thresholds for THIS index.
  print("Calculating zonal stats...")
  q_stats <- zonal(index_raster, veg_raster, fun = function(x) {
    quantile(x, probs = seq(0, 1, 0.1), na.rm = TRUE)
  })

  threshold_matrix <- as.matrix(q_stats[, -1])
  rownames(threshold_matrix) <- q_stats[, 1]

  # STEP B: chunked classification (uses the current index's threshold matrix).
  classify_block <- function(v, n) {
    out <- rep(NA_real_, length(v))
    present_veg <- unique(na.omit(v))

    for (veg_id in present_veg) {
      idx     <- which(v == veg_id)
      row_key <- as.character(veg_id)   # match the matrix rownames

      if (!(row_key %in% rownames(threshold_matrix))) next

      breaks <- threshold_matrix[row_key, ]
      if (any(is.na(breaks))) next       # skip PCTs with incomplete percentiles

      breaks <- sort(breaks)
      bins   <- findInterval(n[idx], breaks, all.inside = TRUE)
      out[idx] <- bins                    # 1 = warmest decile ... 10 = coolest
    }
    return(out)
  }

  # STEP C: execute block-by-block.
  print("Starting classification...")
  final_raster <- lapp(sds(list(veg_raster, index_raster)),
                       fun = classify_block,
                       filename = output_filename,
                       overwrite = TRUE)

  print(paste("Saved to:", output_filename))
  return(final_raster)
}

# --- Execution ---------------------------------------------------------------
res1 <- run_index_classification(veg_r, rast(thermal_input_1), output_name_1)
res2 <- run_index_classification(veg_r, rast(thermal_input_2), output_name_2)

print("All processes complete!")
plot(res1, main = paste("Result:", basename(output_name_1)))

# NOTE: The CHRI (TempMoist_combined.tif) is the SUM of an NDMI decile raster and
# one of these thermal decile rasters. That summation step was performed outside
# these scripts — see README, Open Q1.
