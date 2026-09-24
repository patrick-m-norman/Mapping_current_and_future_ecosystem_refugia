# ============================================================================
# REFUGIA ANALYSIS: TENURE CLASS VS. TEMPMOIST COMBINED VALUES
# -----------------------------------------------------------------------------
# Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
#        (Climate Risk Management). See Section 2.4, Table 1 and Results 3.1.
#
# PURPOSE
#   Evaluates the distribution of TempMoist_combined.tif (CHRI) values across
#   different NSW land tenure classes to quantify where high-likelihood refugial
#   zones (values 18-20) occur. Produces the tenure breakdown reported in Table 1
#   and the discussion of private-land refugia.
#
# INPUTS (relative paths — set base_dir to your data location):
#   * TempMoist_combined.tif : CHRI raster (sum of NDMI + thermal deciles, values 2-20)
#   * Area_per_tenure_categories/Tenure_aggregated.gpkg : NSW land tenure polygons
# OUTPUTS (written to Refugia_Tenure_Analysis_Results/):
#   * tenure_class_value_counts_long.csv / wide.csv
#   * high_value_refugia_by_tenure.csv
#   * value_distribution_by_tenure.png, high_value_percentage_by_tenure.png,
#     value_boxplot_by_tenure.png
# ============================================================================

library(terra)
library(sf)
library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(exactextractr)

# ============================================================================
# 1. SET FILE PATHS (relative — set base_dir to your data location)
# ============================================================================
base_dir <- "." 
raster_path <- file.path(base_dir, "TempMoist_combined.tif")
vector_path <- file.path(base_dir, "Area_per_tenure_categories", "Tenure_aggregated.gpkg")

# ============================================================================
# 2. LOAD DATA
# ============================================================================
cat("Loading raster data...\n")
raster_data <- rast(raster_path)
print(raster_data)

cat("\nLoading vector data...\n")
tenure_polygons <- st_read(vector_path, quiet = TRUE)
print(tenure_polygons)

cat("\nUnique tenure classes:\n")
print(unique(tenure_polygons$TenureClass))

# ============================================================================
# 3. EXTRACT RASTER VALUES FOR EACH POLYGON
# ============================================================================
cat("\nExtracting raster values for each polygon using exactextractr...\n")

id_col <- if ("fid" %in% names(tenure_polygons)) "fid" else NULL
cols_to_include <- c("TenureClass")
if (!is.null(id_col)) cols_to_include <- c(cols_to_include, id_col)

extracted_list <- exact_extract(
  raster_data,
  tenure_polygons,
  fun = NULL,               # return raw cell values
  include_cols = cols_to_include
)

extracted_with_tenure <- bind_rows(extracted_list)
cat("Extraction complete. Total cells extracted:", nrow(extracted_with_tenure), "\n")

# ============================================================================
# 3b. FILTER DATA — remove NA values and Unresolved tenure classes
# ============================================================================
cat("\nFiltering data: removing NA values and 'Unresolved' tenure classes...\n")

extracted_clean <- extracted_with_tenure %>%
  filter(
    !is.na(TenureClass),
    !grepl("Unresolved", TenureClass, ignore.case = TRUE),
    !is.na(value)
  ) %>%
  mutate(TenureClass = gsub("National Parks?", "Protected Areas", TenureClass, ignore.case = TRUE))

cat("Cells after filtering:", nrow(extracted_clean), "\n")
cat("Tenure classes in cleaned data:\n")
print(unique(extracted_clean$TenureClass))

# ============================================================================
# 4. COUNT VALUES PER POLYGON AND TENURE CLASS
# ============================================================================
cat("\nCounting value frequencies per polygon...\n")

has_fid <- "fid" %in% names(extracted_clean)

if (has_fid) {
  value_counts_per_polygon <- extracted_clean %>%
    group_by(fid, TenureClass, value) %>%
    summarise(cell_count = n(), .groups = "drop")
} else {
  cat("Note: No 'fid' column found. Counting values by TenureClass only.\n")
  value_counts_per_polygon <- extracted_clean %>%
    group_by(TenureClass, value) %>%
    summarise(cell_count = n(), .groups = "drop")
}

# ============================================================================
# 5. AGGREGATE BY TENURE CLASS
# ============================================================================
cat("\nAggregating counts by tenure class...\n")

tenure_value_summary <- value_counts_per_polygon %>%
  group_by(TenureClass, value) %>%
  summarise(
    total_cells = sum(cell_count),
    num_polygons_with_value = n(),
    .groups = "drop"
  )

tenure_totals <- extracted_clean %>%
  group_by(TenureClass) %>%
  summarise(total_cells_in_class = n(), .groups = "drop")

tenure_value_summary <- tenure_value_summary %>%
  left_join(tenure_totals, by = "TenureClass") %>%
  mutate(percentage_of_class = (total_cells / total_cells_in_class) * 100)

# ============================================================================
# 6. IDENTIFY HIGH-VALUE REFUGIA AREAS
# ============================================================================
cat("\nAnalyzing high-value refugia areas...\n")

high_value_threshold <- 18

# Cell area in hectares.
e <- ext(raster_data)
res_x <- abs(res(raster_data)[1])
res_y <- abs(res(raster_data)[2])

win <- ext(
  xmin(e) + 0.4 * (xmax(e) - xmin(e)),
  ymin(e) + 0.4 * (ymax(e) - ymin(e)),
  xmin(e) + 0.6 * (xmax(e) - xmin(e)),
  ymin(e) + 0.6 * (ymax(e) - ymin(e))
)

cell_area_m2 <- tryCatch(mean(values(area(crop(raster_data, win))), na.rm = TRUE),
                         error = function(err) NA_real_)

if (is.na(cell_area_m2)) {
  cat("Warning: terra::area() failed; computing area from resolution instead.\n")
  crs_desc <- tryCatch(paste(crs(raster_data, describe = TRUE), collapse = " "),
                       error = function(err) "")
  is_geog  <- grepl("GEOGCS", crs_desc, ignore.case = TRUE)

  if (is_geog || (nchar(crs_desc) == 0 && max(res_x, res_y) < 1)) {
    mid_lat   <- (ymin(e) + ymax(e)) / 2
    m_per_deg <- pi * 6378137 / 180
    cell_area_m2 <- res_x * res_y * m_per_deg^2 * cos(mid_lat * pi / 180)
  } else {
    cell_area_m2 <- res_x * res_y
  }
}

cell_area_ha <- cell_area_m2 / 10000
cat("Raster resolution:", res_x, "x", res_y,
    "| Cell area: ~", round(cell_area_m2, 1), "m^2 (", round(cell_area_ha, 4), "ha per cell)\n")

high_value_summary <- tenure_value_summary %>%
  filter(value >= high_value_threshold) %>%
  group_by(TenureClass) %>%
  summarise(
    total_high_value_cells = sum(total_cells),
    high_value_area_ha     = sum(total_cells) * cell_area_ha,
    total_cells_in_class   = first(total_cells_in_class),
    class_total_area_ha    = first(total_cells_in_class) * cell_area_ha,
    percentage_high_values = (sum(total_cells) / first(total_cells_in_class)) * 100,
    .groups = "drop"
  ) %>%
  arrange(desc(percentage_high_values))

# Append a TOTAL row for the CSV output.
total_row <- high_value_summary %>%
  summarise(
    TenureClass            = "TOTAL",
    total_high_value_cells = sum(total_high_value_cells),
    high_value_area_ha     = sum(high_value_area_ha),
    total_cells_in_class   = sum(total_cells_in_class),
    class_total_area_ha    = sum(class_total_area_ha),
    percentage_high_values = (sum(total_high_value_cells) / sum(total_cells_in_class)) * 100,
    .groups = "drop"
  )

high_value_csv <- bind_rows(high_value_summary, total_row) %>%
  mutate(across(c(high_value_area_ha, class_total_area_ha), ~ round(.x, 1)))

cat("\n=== HIGH-VALUE REFUGIA SUMMARY (values >= ", high_value_threshold, ") ===\n", sep = "")
print(high_value_csv)

# ============================================================================
# 7. CREATE COMPREHENSIVE OUTPUT TABLES
# ============================================================================
tenure_wide <- tenure_value_summary %>%
  select(TenureClass, value, total_cells, percentage_of_class) %>%
  pivot_wider(
    names_from = value,
    values_from = c(total_cells, percentage_of_class),
    names_glue = "{value}_{.value}"
  )

output_dir <- file.path(base_dir, "Refugia_Tenure_Analysis_Results")
dir.create(output_dir, showWarnings = FALSE)

write_csv(tenure_value_summary, file.path(output_dir, "tenure_class_value_counts_long.csv"))
write_csv(tenure_wide,          file.path(output_dir, "tenure_class_value_counts_wide.csv"))
write_csv(high_value_csv,       file.path(output_dir, "high_value_refugia_by_tenure.csv"))

cat("\nResults saved to:", output_dir, "\n")

# ============================================================================
# 8. VISUALIZATIONS
# ============================================================================
cat("\nCreating visualizations...\n")

p1 <- ggplot(tenure_value_summary, aes(x = factor(TenureClass), y = percentage_of_class, fill = factor(value))) +
  geom_bar(stat = "identity", position = "stack") +
  scale_fill_viridis_d(option = "plasma", name = "TempMoist\nValue", direction = -1) +
  labs(title = "Distribution of TempMoist Values by Tenure Class",
       subtitle = paste("Higher values indicate higher likelihood of refugia (threshold =", high_value_threshold, "+)"),
       x = "Tenure Class",
       y = "% of Total Cells in Class") +
  theme_minimal(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1), legend.position = "right")
ggsave(file.path(output_dir, "value_distribution_by_tenure.png"), plot = p1, width = 12, height = 6, dpi = 300)

p2 <- ggplot(high_value_summary, aes(x = reorder(TenureClass, percentage_high_values),
                                      y = percentage_high_values,
                                      fill = percentage_high_values)) +
  geom_bar(stat = "identity") +
  scale_fill_gradient(low = "lightblue", high = "darkred", name = "% High Values") +
  labs(title = paste("Percentage of High-Value Refugia Cells (>= ", high_value_threshold, ") by Tenure Class"),
       subtitle = "Higher bars indicate tenure classes with more likely refugial areas",
       x = "Tenure Class",
       y = "% of Cells in High-Value Range") +
  theme_minimal(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1), legend.position = "right")
ggsave(file.path(output_dir, "high_value_percentage_by_tenure.png"), plot = p2, width = 10, height = 6, dpi = 300)

p3 <- ggplot(extracted_clean, aes(x = factor(TenureClass), y = value)) +
  geom_boxplot(fill = "gray85", color = "black", outlier.shape = NA, width = 0.6, alpha = 0.7) +
  labs(title = "Distribution of Refugia Scores by Tenure Class",
       subtitle = "Boxplots show median, IQR, and range; points indicate data density",
       x = "Tenure",
       y = "Refugia score") +
  scale_y_continuous(expand = expansion(mult = c(0.02, 0.08))) +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
        plot.subtitle = element_text(size = 12, hjust = 0.5, color = "gray40"),
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(size = 12),
        axis.title.y = element_text(size = 14),
        panel.grid.minor = element_blank(),
        panel.border = element_rect(color = "black", fill = NA, linewidth = 0.5))
ggsave(file.path(output_dir, "value_boxplot_by_tenure.png"), plot = p3, width = 11, height = 6.5, dpi = 300)

# ============================================================================
# 9. PRINT SUMMARY STATISTICS
# ============================================================================
cat("\n", rep("=", 70), "\n", sep = "")
cat("SUMMARY: REFUGIA ANALYSIS BY TENURE CLASS\n")
cat(rep("=", 70), "\n\n", sep = "")

for (tenure in unique(extracted_clean$TenureClass)) {
  cat(paste0("\n--- ", tenure, " ---\n"))
  tenure_data <- extracted_clean %>% filter(TenureClass == tenure)
  total_cells   <- nrow(tenure_data)
  mean_value    <- mean(tenure_data$value, na.rm = TRUE)
  median_value  <- median(tenure_data$value, na.rm = TRUE)
  sd_value      <- sd(tenure_data$value, na.rm = TRUE)

  low_values  <- sum(tenure_data$value < 10, na.rm = TRUE)
  mid_values  <- sum(tenure_data$value >= 10 & tenure_data$value <= 17, na.rm = TRUE)
  high_values <- sum(tenure_data$value >= 18, na.rm = TRUE)

  cat(sprintf("  Total cells: %d\n", total_cells))
  cat(sprintf("  Mean value: %.2f\n", mean_value))
  cat(sprintf("  Median value: %.1f\n", median_value))
  cat(sprintf("  Std deviation: %.2f\n", sd_value))
  cat(sprintf("\n  Value distribution:\n"))
  cat(sprintf("    Low likelihood (2-9):   %d cells (%.1f%%)\n", low_values, (low_values/total_cells)*100))
  cat(sprintf("    Medium likelihood (10-17): %d cells (%.1f%%)\n", mid_values, (mid_values/total_cells)*100))
  cat(sprintf("    High likelihood (18-20): %d cells (%.1f%%)\n", high_values, (high_values/total_cells)*100))
}

cat("\n", rep("=", 70), "\n", sep = "")
cat("Analysis complete! Check the output directory for detailed results and plots.\n")
cat(rep("=", 70), "\n", sep = "")
