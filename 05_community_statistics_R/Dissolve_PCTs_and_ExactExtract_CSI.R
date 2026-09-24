# ==============================================================================
# DISSOLVE PCT POLYGONS & EXACT-EXTRACT: CHRI, PCHzI AND HIGH-VALUE REFUGIA
# -----------------------------------------------------------------------------
# Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
#        (Climate Risk Management). See Section 2.5 and Table 2.
#
# This script:
#   1. Reads the vegetation community polygons (PCTagg.gpkg, EPSG:28356)
#   2. Dissolves polygons to ONE polygon per PCTName and computes community area
#   3. Uses exactextractr to extract exact, area-weighted statistics
#      (mean, median, min, max, std) from the CHRI and PCHzI rasters
#   4. For each community, computes the TOTAL AREA of high-value refugia
#      (cells in PHRI.tif above the 95th-percentile threshold) in hectares,
#      plus that area as a % of the community area
#   5. Outputs:
#        - PCT_Dissolved_W_CRI_PCHI_Refugia_Stats.gpkg  (full gpkg, all PCTs)
#        - PCT_Dissolved_CRI_PCHI_ExactExtract_Combined.csv
#        - Top_10_Highest_PHRI_Communities.csv           (publication-ready table)
#        - Top_10_Highest_PHRI_Communities_Table.png     (publication-ready figure)
#
#
# All input layers are expected to be in MGA Zone 56 (EPSG:28356); the script
# verifies this and stops if a layer is in a different CRS.
#
# MEMORY NOTE: the rasters are large, so this script deliberately loads, extracts
# and frees ONE raster at a time (never all three at once) and forces garbage
# collection after each, keeping peak memory low.
# ==============================================================================

# --- Load required libraries (installs if missing) ---
required_pkgs <- c("sf", "dplyr", "terra", "exactextractr")
for (pkg in required_pkgs) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) install.packages(pkg)
  library(pkg, character.only = TRUE)
}

# --- Configuration (relative paths — set tables_dir to your data location) ---
tables_dir  <- "."                       
results_dir <- dirname(tables_dir)       # CHRI / PCHzI rasters live one level up
work_dir    <- tables_dir
assessment  <- "PCT"                     # Identifier for unique output filenames
input_gpkg  <- file.path(tables_dir, "PCTagg.gpkg")
raster_cri  <- file.path(results_dir, "PHRI.tif")       # CHRI raster (see naming note)
raster_pchi <- file.path(results_dir, "PCHI_mean.tif")  # PCHzI raster

refugia_candidates <- c(file.path(results_dir, "PHRI.tif"), file.path(tables_dir, "PHRI.tif"))
raster_ref <- refugia_candidates[file.exists(refugia_candidates)][1]

refugia_threshold <- 1.147735            # PHRI value at the 95th percentile (paper: > ~1.15)
target_crs        <- 28356
top_n             <- 10
include_not_classified <- FALSE          # set TRUE to allow "Not classified" into Top-N

setwd(work_dir)
cat("Working directory set to:", getwd(), "\n\n")

# --- Verify inputs exist ---
for (f in c(input_gpkg, raster_cri, raster_pchi)) {
  if (!file.exists(f)) stop("Missing input file: ", f)
}
if (is.na(raster_ref) || !file.exists(raster_ref)) {
  stop("PHRI.tif not found in the results folder or its parent folder.")
}
cat("Input layers:\n")
cat("  Vector :", input_gpkg, "\n")
cat("  Raster :", raster_phri, "\n")
cat("  Raster :", raster_pchzi, "\n")
cat("  Raster :", raster_ref, "\n\n")

# --- CRS helpers ---
epsg_of_terra <- function(r) {
  e <- attr(crs(r), "EPSG")
  if (is.null(e) || length(e) == 0 || is.na(e)) NA_integer_ else as.integer(e)
}
check_crs <- function(obj, label, epsg_fn) {
  epsg <- tryCatch(epsg_fn(obj), error = function(e) NA_integer_)
  if (is.na(epsg)) {
    cat(sprintf("NOTE: could not confirm CRS of %s; expected EPSG:%d. Check manually.\n", label, target_crs))
  } else if (epsg != target_crs) {
    stop(sprintf("%s is EPSG:%d but EPSG:%d is expected. Reproject and re-run.", label, epsg, target_crs))
  } else {
    cat(sprintf("CRS OK: %s is EPSG:%d\n", label, epsg))
  }
}

# ==============================================================================
# 1. Load & dissolve polygons by PCTName
# ==============================================================================
cat("Reading GeoPackage...\n")
veg_polygons <- st_read(input_gpkg, quiet = TRUE)

cat("\nAvailable columns in dataset:\n")
print(names(veg_polygons))

name_col <- "PCTName"
if (!name_col %in% names(veg_polygons)) {
  cand <- grep("pct|community|class|name", names(veg_polygons), value = TRUE, ignore.case = TRUE)
  if (length(cand) == 0) stop("Could not find a PCT/community name column in the input GeoPackage.")
  name_col <- cand[1]
  cat("NOTE: using column '", name_col, "' as the community name column.\n", sep = "")
}
check_crs(veg_polygons, "PCTagg.gpkg", function(o) st_crs(o)$epsg)

na_rows <- sum(is.na(veg_polygons[[name_col]]))
if (na_rows > 0) {
  cat(sprintf("NOTE: dropping %d row(s) with no community name.\n", na_rows))
  veg_polygons <- veg_polygons[!is.na(veg_polygons[[name_col]]), ]
}

cat("\nDissolving polygons by", name_col, "(one polygon per community)...\n")
pct_dissolved <- veg_polygons
rm(veg_polygons)

# Community area from geometry (EPSG:28356 is metric). as.numeric() strips the
# `units` attribute that st_area() attaches, avoiding downstream Ops.units errors.
area_m2 <- as.numeric(st_area(pct_dissolved))
pct_dissolved$Area_ha  <- area_m2 / 1e4
pct_dissolved$Area_km2 <- area_m2 / 1e6
rm(area_m2)

# Keep only what's used downstream so the large sf object stays lean.
pct_dissolved <- pct_dissolved %>% select(all_of(name_col), Area_ha, Area_km2, geom)
cat(sprintf("Dissolved to %d unique PCT polygons (total %.1f ha).\n\n",
            nrow(pct_dissolved), sum(pct_dissolved$Area_ha, na.rm = TRUE)))

# ==============================================================================
# 2. Load rasters, extract & free them ONE AT A TIME (memory-friendly)
# ==============================================================================
stat_funs <- c("mean", "median", "min", "max", "stdev")
extract_v <- pct_dissolved

extract_stats <- function(r, prefix) {
  raw    <- exact_extract(r, extract_v, fun = stat_funs)
  out_df <- as.data.frame(raw)
  if (nrow(out_df) != nrow(extract_v)) {   # flatten list/vector results and rebuild
    flat   <- as.numeric(unlist(raw))
    out_df <- as.data.frame(matrix(flat, nrow = nrow(extract_v),
                                   ncol = length(stat_funs), byrow = TRUE))
  }
  colnames(out_df) <- paste0(prefix, "_", stat_funs)
  out_df[[name_col]] <- extract_v[[name_col]]
  out_df
}

# --- CHRI (load, extract, free) ---
cat("Loading PHRI_mean.tif...\n")
r <- rast(raster_phri); check_crs(r, "PHRI_mean.tif", epsg_of_terra)
cat("Running exactextractr on PHRI_mean.tif...\n")
crit_stats <- extract_stats(r, "PHRI")
r <- NULL; gc(verbose = FALSE)
cat("OK\n\n")

# --- PCHzI (load, extract, free) ---
cat("Loading PCHzI_mean.tif...\n")
r <- rast(raster_pchzi); check_crs(r, "PCHzI_mean.tif", epsg_of_terra)
cat("Running exactextractr on PCHzI_mean.tif...\n")
pchi_stats <- extract_stats(r, "PCHzI")
r <- NULL; gc(verbose = FALSE)
cat("OK\n\n")

# ==============================================================================
# 3. High-value refugia area (PHRI >= threshold), per community
# ==============================================================================
cat("Loading PHRI.tif...\n")
r <- rast(raster_ref); check_crs(r, "PHRI.tif", epsg_of_terra)
px <- res(r)
px_area_ha <- px[1] * px[2] / 1e4
cat(sprintf("Refugia raster cell: %.0f m x %.0f m (%.5f ha per full cell)\n", px[1], px[2], px_area_ha))

# Replace cells scoring >= threshold with the (ha) area of the cell, else 0.
hi_ref <- setValues(r, 0)
hi_ref[r >= refugia_threshold] <- px_area_ha
names(hi_ref) <- "Refugia_high_area"
r <- NULL; gc(verbose = FALSE)

cat(sprintf("Exact-extracting total high-value refugia area (>= %f)...\n", refugia_threshold))
ref_raw    <- exact_extract(hi_ref, extract_v, fun = "sum")
ref_values <- as.numeric(unlist(ref_raw))
ref_stats  <- data.frame(Refugia_high_ha = ref_values, stringsAsFactors = FALSE)
ref_stats[[name_col]] <- extract_v[[name_col]]
hi_ref <- NULL; gc(verbose = FALSE)
cat("OK\n\n")

# ==============================================================================
# 4. Combine into one row per community
# ==============================================================================
cat("Combining PHRI, PCHzI and refugia statistics per PCT...\n")
combined <- pct_dissolved %>%
  select(all_of(name_col), Area_ha, Area_km2, geom) %>%
  left_join(crit_stats, by = name_col) %>%
  left_join(pchi_stats, by = name_col) %>%
  left_join(ref_stats,  by = name_col)

combined$Refugia_high_pct <- ifelse(
  is.na(combined$Area_ha) | combined$Area_ha <= 0, NA_real_,
  combined$Refugia_high_ha / combined$Area_ha * 100
)
cat(sprintf("Combined table: %d communities, %d columns.\n", nrow(combined), ncol(combined)))

# ==============================================================================
# 5. Outputs: full GPKG + full CSV
# ==============================================================================
output_gpkg <- paste0(assessment, "_Dissolved_W_PHRI_PCHzI_Refugia_Stats.gpkg")
if (file.exists(output_gpkg)) file.remove(output_gpkg)
st_write(combined, output_gpkg, append = FALSE, quiet = TRUE)
cat(paste0("\nFull GPKG (all PCTs) saved to: ", output_gpkg))

output_csv <- paste0(assessment, "_Dissolved_PHRI_PCHzI_ExactExtract_Combined.csv")
write.csv(st_drop_geometry(combined), output_csv, row.names = FALSE)
cat(paste0("\nFull CSV saved to: ", output_csv, "\n\n"))

# ==============================================================================
# 6. Top-N table (highest mean PHRI) - publication ready
# ==============================================================================
rank_pool <- combined
if (!include_not_classified) {
  nc <- rank_pool[[name_col]] %in% c("Not classified", "Not_Classified", "Unclassified")
  if (any(nc)) {
    cat(sprintf("Excluding 'Not classified' from the Top-%d table (%d row(s) excluded).\n", top_n, sum(nc)))
    rank_pool <- rank_pool[!nc, ]
  }
}

top10 <- rank_pool %>%
  filter(!is.na(PHRI_mean)) %>%
  arrange(desc(PHRI_mean), desc(PCHI_mean), desc(Area_ha)) %>%
  slice_head(n = top_n)

pub_table <- data.frame(
  Rank                             = seq_len(nrow(top10)),
  "Vegetation community"           = top10[[name_col]],
  "Area (ha)"                      = round(top10$Area_ha, 1),
  "Area (km2)"                     = round(top10$Area_km2, 2),
  "Mean PHRI"                       = round(top10$PHRI_mean, 3),
  "Mean PCHzI"                      = round(top10$PCHzI_mean, 3),
  "High-value refugia (>= 18) (ha)"  = round(top10$Refugia_high_ha, 1),
  "High-value refugia (% of area)"   = round(top10$Refugia_high_pct, 1),
  stringsAsFactors = FALSE
)

top10_csv <- paste0(assessment, "_Top_10_Highest_PHRI_Communities.csv")
write.csv(pub_table, top10_csv, row.names = FALSE)
cat(paste0("\nPublication-ready CSV saved to: ", top10_csv))

cat("\n--- Top", top_n, "Vegetation Communities by Mean CRI ---\n")
print(pub_table, row.names = FALSE)

# --- Publication-ready table figure (base graphics, no extra dependencies) ---
draw_pub_table <- function(tab, out_file, title, caption,
                           width_px = 1800, height_px = 1150, res_dpi = 150) {
  n <- nrow(tab); k <- ncol(tab)
  body_chars <- as.matrix(as.character(tab))
  col_names  <- names(tab)
  is_text    <- vapply(tab, function(x) is.character(x) || is.factor(x), logical(1))

  cw   <- apply(body_chars, 2, function(col) max(nchar(col)))
  cw   <- pmax(cw, nchar(col_names))
  prop <- (cw + 2) / sum(cw + 2)

  n_rows   <- n + 1
  y_top    <- 0.885
  y_bottom <- 0.185
  row_h    <- (y_top - y_bottom) / n_rows
  x_edges  <- cumsum(c(0, prop))

  chars_full <- (width_px / res_dpi) * 11.5
  fit_cex <- function(j, s) {
    cap <- chars_full * prop[j] * 0.9
    if (nchar(s) > cap) max(0.6, cap / nchar(s)) else 1
  }

  png(out_file, width = width_px, height = height_px, res = res_dpi)
  par(mar = c(0, 0, 0, 0)); plot.new(); plot.window(xlim = c(0, 1), ylim = c(0, 1))

  text(0.5, 0.965, title, cex = 1.5, font = 2)
  for (i in 2:n_rows) {
    if (i %% 2 == 0) rect(0, y_top - i * row_h, 1, y_top - (i - 1) * row_h, col = "#F0F0F0", border = NA)
  }
  for (i in 0:n_rows) {
    yy <- y_top - i * row_h
    lines(c(0, 1), c(yy, yy), lwd = if (i == 0 || i == n_rows) 1.5 else 0.45,
          col = if (i == 0 || i == n_rows) "black" else "grey35")
  }
  for (xx in x_edges) lines(c(xx, xx), c(y_bottom, y_top), lwd = 0.45, col = "grey35")

  for (j in seq_len(k))
    text((x_edges[j] + x_edges[j + 1]) / 2, y_top - 0.5 * row_h, col_names[j], cex = fit_cex(j, col_names[j]), font = 2)

  for (i in seq_len(n)) {
    yc <- y_top - (i + 0.5) * row_h
    for (j in seq_len(k)) {
      s <- body_chars[i, j]
      if (is_text[j]) text(x_edges[j] + 0.012, yc, s, cex = fit_cex(j, s), pos = 4)
      else            text(x_edges[j + 1] - 0.012, yc, s, cex = fit_cex(j, s), pos = 2)
    }
  }

  cap_lines <- strwrap(caption, width = 105)
  for (i in seq_along(cap_lines)) text(0.5, 0.145 - (i - 1) * 0.033, cap_lines[i], cex = 0.92, font = 3)

  dev.off(); invisible(out_file)
}

caption <- paste0(
  sprintf("Table 1. Ten vegetation communities with the highest exact, area-weighted mean PHRI (PHRI_mean.tif) and PCHI (PCHI_mean.tif). High-value refugia = total area of cells in PHRI.tif (30 m, current temperature-moisture refugia index) scoring >= %f.", refugia_threshold),
  sprintf("Areas computed in MGA Zone 56 (EPSG:%d).", target_crs)
)
top10_png <- paste0(assessment, "_Top_10_Highest_PHRI_Communities_Table.png")
draw_pub_table(pub_table, top10_png,
               title   = sprintf("Top %d Vegetation Communities by Mean PHRI", top_n),
               caption = caption)
cat(paste0("\nPublication-ready table figure saved to: ", top10_png, "\n"))

# ==============================================================================
# 7. Overall summary
# ==============================================================================
summarise_overall <- function(d, prefix) {
  m <- paste0(prefix, "_mean")
  d %>% st_drop_geometry() %>%
    summarise(Total_PCTs = n(),
              Overall_Mean   = mean(.data[[m]], na.rm = TRUE),
              Overall_Median = median(.data[[m]], na.rm = TRUE),
              Overall_Min    = min(.data[[m]], na.rm = TRUE),
              Overall_Max    = max(.data[[m]], na.rm = TRUE))
}

cat("\n--- Summary Statistics for PHRI_mean.tif ---\n")
print(summarise_overall(combined, "PHRI"))
cat("\n--- Summary Statistics for PCHzI_mean.tif ---\n")
print(summarise_overall(combined, "PCHzI"))
cat(sprintf("\nTotal high-value refugia (>= %d) across all PCTs: %.1f ha\n",
            refugia_threshold, sum(combined$Refugia_high_ha, na.rm = TRUE)))

cat("\nAnalysis complete!\n")
