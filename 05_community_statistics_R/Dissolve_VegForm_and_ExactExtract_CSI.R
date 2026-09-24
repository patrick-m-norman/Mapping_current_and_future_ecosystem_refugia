# ==============================================================================
# DISSOLVE VEGETATION FORM POLYGONS & EXACT-EXTRACT: CHRI, PCHzI AND HIGH-VALUE REFUGIA
# -----------------------------------------------------------------------------
# Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
#        (Climate Risk Management). See Section 2.5 and Table 3.
#
# This script is the vegetation-form (broad vegetation type) version of
# Dissolve_PCTs_and_ExactExtract_CSI.R. It groups by the 'vegForm' column instead
# of PCTName and outputs statistics for ALL distinct vegetation forms, ranked by
# mean CHRI.
#
# Outputs:
#   * VegForm_Dissolved_PHRI_PCHzI_ExactExtract_Combined.csv
#   * VegForm_All_Categories_Highest_PHRI_Table.csv / .png  (publication-ready)
#
# ==============================================================================

required_pkgs <- c("sf", "dplyr", "terra", "exactextractr")
for (pkg in required_pkgs) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) install.packages(pkg)
  library(pkg, character.only = TRUE)
}

tables_dir  <- "."                       
results_dir <- dirname(tables_dir)
work_dir    <- tables_dir
assessment  <- "VegForm"
input_gpkg  <- file.path(tables_dir, "pct_vegform.gpkg")
raster_phri  <- file.path(results_dir, "PHRI.tif")
raster_pchzi <- file.path(results_dir, "PCHzI_mean.tif")

refugia_candidates <- c(file.path(results_dir, "PHRI.tif"), file.path(tables_dir, "PHRI.tif"))
raster_ref <- refugia_candidates[file.exists(refugia_candidates)][1]

refugia_threshold <- 1.147735            # PHRI value at the 95th PHRI percentile
target_crs        <- 28356
exclude_not_classified <- FALSE

setwd(work_dir)
cat("Working directory set to:", getwd(), "\n\n")

for (f in c(input_gpkg, raster_cri, raster_pchi)) {
  if (!file.exists(f)) stop("Missing input file: ", f)
}
if (is.na(raster_ref) || !file.exists(raster_ref)) stop("PHRI.tif not found.")

cat("Input layers:\n")
cat("  Vector :", input_gpkg, "\n")
cat("  Raster :", raster_cri, "\n")
cat("  Raster :", raster_pchi, "\n")
cat("  Raster :", raster_ref, "\n\n")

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
# 1. Load & dissolve polygons by vegForm
# ==============================================================================
cat("Reading GeoPackage...\n")
veg_polygons <- st_read(input_gpkg, quiet = TRUE)

cat("\nAvailable columns in dataset:\n")
print(names(veg_polygons))

name_col <- "vegForm"
if (!name_col %in% names(veg_polygons)) {
  cand <- grep("vegform|veg_form|form", names(veg_polygons), value = TRUE, ignore.case = TRUE)
  if (length(cand) == 0) stop(sprintf("No 'vegForm' column found. Available columns: %s",
                                      paste(names(veg_polygons), collapse = ", ")))
  name_col <- cand[1]
  cat("NOTE: using column '", name_col, "' as the vegetation form column.\n", sep = "")
}
check_crs(veg_polygons, "pct_vegform.gpkg", function(o) st_crs(o)$epsg)

na_rows <- sum(is.na(veg_polygons[[name_col]]))
if (na_rows > 0) {
  cat(sprintf("NOTE: dropping %d row(s) with no %s value.\n", na_rows, name_col))
  veg_polygons <- veg_polygons[!is.na(veg_polygons[[name_col]]), ]
}

cat("\nDissolving polygons by", name_col, "(one polygon per form)...\n")
form_dissolved <- veg_polygons
rm(veg_polygons)

area_m2 <- as.numeric(st_area(form_dissolved))
form_dissolved$Area_ha  <- area_m2 / 1e4
form_dissolved$Area_km2 <- area_m2 / 1e6
rm(area_m2)

geom_col <- attr(form_dissolved, "sf_column")
form_dissolved <- form_dissolved %>% select(all_of(name_col), Area_ha, Area_km2, all_of(geom_col))

n_forms <- nrow(form_dissolved)
distinct_forms <- sort(unique(form_dissolved[[name_col]]))
cat(sprintf("Dissolved to %d distinct %s categories (total %.1f ha):\n", n_forms, name_col,
            sum(form_dissolved$Area_ha, na.rm = TRUE)))
print(distinct_forms)
cat("\n")

# ==============================================================================
# 2. Load rasters, extract & free them ONE AT A TIME
# ==============================================================================
stat_funs <- c("mean", "median", "min", "max", "stdev")
extract_v <- form_dissolved

extract_stats <- function(r, prefix) {
  raw    <- exact_extract(r, extract_v, fun = stat_funs)
  out_df <- as.data.frame(raw)
  if (nrow(out_df) != nrow(extract_v)) {
    flat   <- as.numeric(unlist(raw))
    out_df <- as.data.frame(matrix(flat, nrow = nrow(extract_v),
                                   ncol = length(stat_funs), byrow = TRUE))
  }
  colnames(out_df) <- paste0(prefix, "_", stat_funs)
  out_df[[name_col]] <- extract_v[[name_col]]
  out_df
}

cat("Loading PHRI_mean.tif...\n")
r <- rast(raster_phri); check_crs(r, "PHRI_mean.tif", epsg_of_terra)
cat("Running exactextractr on PHRI_mean.tif...\n")
crit_stats <- extract_stats(r, "PHRI")
r <- NULL; gc(verbose = FALSE)
cat("OK\n\n")

cat("Loading PCHzI_mean.tif...\n")
r <- rast(raster_pchi); check_crs(r, "PCHzI_mean.tif", epsg_of_terra)
cat("Running exactextractr on PCHzI_mean.tif...\n")
pchi_stats <- extract_stats(r, "PCHzI")
r <- NULL; gc(verbose = FALSE)
cat("OK\n\n")

# ==============================================================================
# 3. High-value refugia area (PHRI >= threshold), per form
# ==============================================================================
cat("Loading PHRI.tif...\n")
r <- rast(raster_ref); check_crs(r, "PHRI.tif", epsg_of_terra)
px <- res(r)
px_area_ha <- px[1] * px[2] / 1e4
cat(sprintf("Refugia raster cell: %.0f m x %.0f m (%.5f ha per full cell)\n", px[1], px[2], px_area_ha))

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
# 4. Combine into one row per vegetation form
# ==============================================================================
cat("Combining PHRI, PCHzI and refugia statistics per", name_col, "...\n")
combined <- form_dissolved %>%
  select(all_of(name_col), Area_ha, Area_km2, all_of(geom_col)) %>%
  left_join(crit_stats, by = name_col) %>%
  left_join(pchi_stats, by = name_col) %>%
  left_join(ref_stats,  by = name_col)

combined$Refugia_high_pct <- ifelse(
  is.na(combined$Area_ha) | combined$Area_ha <= 0, NA_real_,
  combined$Refugia_high_ha / combined$Area_ha * 100
)
cat(sprintf("Combined table: %d forms, %d columns.\n", nrow(combined), ncol(combined)))

# ==============================================================================
# 5. Outputs: full CSV (all distinct categories)
# ==============================================================================
output_csv <- paste0(assessment, "_Dissolved_PHRI_PCHzI_ExactExtract_Combined.csv")
write.csv(st_drop_geometry(combined), output_csv, row.names = FALSE)
cat(paste0("\nFull CSV saved to: ", output_csv, "\n\n"))

# ==============================================================================
# 6. Table of ALL distinct vegetation forms - publication ready
# ==============================================================================
rank_pool <- combined
if (exclude_not_classified) {
  nc <- rank_pool[[name_col]] %in% c("Not classified", "Not_Classified", "Unclassified")
  if (any(nc)) {
    cat(sprintf("Excluding 'Not classified' from the table (%d row(s) excluded).\n", sum(nc)))
    rank_pool <- rank_pool[!nc, ]
  }
}

ranked_all <- rank_pool %>%
  filter(!is.na(CRI_mean)) %>%
  arrange(desc(CRI_mean), desc(PCHI_mean), desc(Area_ha))

pub_table <- data.frame(
  Rank                             = seq_len(nrow(ranked_all)),
  "Vegetation form"                = ranked_all[[name_col]],
  "Area (ha)"                      = round(ranked_all$Area_ha, 1),
  "Area (km2)"                     = round(ranked_all$Area_km2, 2),
  "Mean PHRI"                       = round(ranked_all$CRI_mean, 3),
  "Mean PCHzI"                      = round(ranked_all$PCHI_mean, 3),
  "High-value refugia (>= 18) (ha)"  = round(ranked_all$Refugia_high_ha, 1),
  "High-value refugia (% of area)"   = round(ranked_all$Refugia_high_pct, 1),
  stringsAsFactors = FALSE
)

pub_csv <- paste0(assessment, "_All_Categories_Highest_PHRI_Table.csv")
write.csv(pub_table, pub_csv, row.names = FALSE)
cat(paste0("Publication-ready CSV (all ", nrow(pub_table), " categories) saved to: ", pub_csv, "\n"))

cat("\n--- All Distinct Vegetation Forms by Mean PHRI ---\n")
print(pub_table, row.names = FALSE)

# --- Publication-ready table figure ---
draw_pub_table <- function(tab, out_file, title, caption,
                           width_px = 1700, height_px = NULL, res_dpi = 150) {
  n <- nrow(tab); k <- ncol(tab)
  if (is.null(height_px)) height_px <- max(900, (n + 3) * 85)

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
    text((x_edges[j] + x_edges[j + 1]) / 2, y_top - 0.5 * row_h, col_names[j],
         cex = fit_cex(j, col_names[j]), font = 2)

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
  sprintf("Table 1. All distinct vegetation forms ranked by exact, area-weighted mean PHRI (PHRI_mean.tif) and PCHzI (PCHzI_mean.tif). High-value refugia = total area of cells in TempMoist_combined.tif (30 m, current temperature-moisture refugia index) scoring >= %d.", refugia_threshold),
  sprintf("Areas computed in MGA Zone 56 (EPSG:%d).", target_crs)
)
pub_png <- paste0(assessment, "_All_Categories_Highest_PHRI_Table.png")
draw_pub_table(pub_table, pub_png,
               title   = sprintf("All Distinct Vegetation Forms by Mean PHRI (n = %d)", nrow(pub_table)),
               caption = caption)
cat(paste0("\nPublication-ready table figure saved to: ", pub_png, "\n"))

# ==============================================================================
# 7. Overall summary
# ==============================================================================
summarise_overall <- function(d, prefix) {
  m <- paste0(prefix, "_mean")
  d %>% st_drop_geometry() %>%
    summarise(Total_VegForms = n(),
              Overall_Mean   = mean(.data[[m]], na.rm = TRUE),
              Overall_Median = median(.data[[m]], na.rm = TRUE),
              Overall_Min    = min(.data[[m]], na.rm = TRUE),
              Overall_Max    = max(.data[[m]], na.rm = TRUE))
}

cat("\n--- Summary Statistics for PHRI_mean.tif ---\n")
print(summarise_overall(combined, "PHRI"))
cat("\n--- Summary Statistics for PCHzI_mean.tif ---\n")
print(summarise_overall(combined, "PCHzI"))
cat(sprintf("\nTotal high-value refugia (>= %d) across all forms: %.1f ha\n",
            refugia_threshold, sum(combined$Refugia_high_ha, na.rm = TRUE)))

cat("\nAnalysis complete!\n")
