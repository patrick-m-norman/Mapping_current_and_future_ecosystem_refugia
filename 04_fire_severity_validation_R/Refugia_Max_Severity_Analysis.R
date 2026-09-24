# ============================================================================
# REFUGIA VALIDATION: MAXIMUM OBSERVED FIRE SEVERITY (EXTREME EVENTS)
# ---------------------------------------------------------------------------
# Paper: Norman et al., "Climate refugia for biodiversity and adaptation options"
#        (Climate Risk Management). See Section 2.4, Results 3.1 and Figure 6.
#
# PURPOSE
#   Independent validation of the Current Habitat Refugia Index (CHRI): tests
#   whether pixels ranked as high-value refugia burned at LOWER severity during
#   extreme fire events over a 7-year Sentinel-2 Fire Extent & Severity Mapping
#   (FESM) record. For each cell the MAXIMUM severity across all years is taken,
#   then:
#     * Spearman rank correlation between CHRI score and max severity
#       (paper reports rho = -0.13, p < 0.001).
#     * Kruskal-Wallis test of max severity across ALL refugia bins
#       (paper reports chi-squared = 201320.78, df = 18, p < 0.001).
#     * Wilcoxon comparison between low- and high-refugia groups.
#   NOTE: these statistical tests were commented out in the working copy; they are
#   re-enabled here so the reported values can be reproduced directly.
#
# INPUTS (relative paths — set base_dir to your data location):
#   * TempMoist_combined.tif : the CHRI raster (values 2-20).
#   * fire_severity_comparison/warped_fesm_tifs/*.tif : one FESM severity raster per year.
# OUTPUTS (written to Refugia_Max_Severity_Analysis_Results/): figures + CSVs.
# ============================================================================

library(terra)
library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(scales)

# ============================================================================
# 1. SET FILE PATHS (relative — set base_dir to your data location)
# ============================================================================
base_dir <- "." 
raster_path <- file.path(base_dir, "TempMoist_combined.tif")
fesm_dir    <- file.path(base_dir, "fire_severity_comparison", "warped_fesm_tifs")
output_dir  <- file.path(base_dir, "Refugia_Max_Severity_Analysis_Results")

dir.create(output_dir, showWarnings = FALSE)

# ============================================================================
# 2. LOAD RASTER DATA
# ============================================================================
cat("Loading refugia raster...\n")
refugia_raster <- rast(raster_path)

fesm_files <- list.files(fesm_dir, pattern = "\\.tif$", full.names = TRUE)

# ============================================================================
# 3. CALCULATE MAXIMUM SEVERITY PER CELL (across all years)
# ============================================================================
cat("\nCalculating maximum fire severity per cell across all years...\n")
fesm_stack <- rast(fesm_files)
max_severity_raster <- app(fesm_stack, fun = max, na.rm = TRUE)

# Align the max-severity raster to the refugia grid.
if (!identical(ext(refugia_raster), ext(max_severity_raster)) ||
    !identical(res(refugia_raster), res(max_severity_raster))) {
  cat("Aligning max severity raster to refugia grid...\n")
  max_severity_aligned <- resample(crop(max_severity_raster, refugia_raster, snap = "near"),
                                   refugia_raster, method = "near")
} else {
  max_severity_aligned <- max_severity_raster
}

# ============================================================================
# 4. EXTRACT AND ANALYZE
# ============================================================================
cat("Extracting paired values (Refugia vs Max Severity)...\n")
combined_raster <- c(refugia_raster, max_severity_aligned)
paired_values   <- as.data.frame(values(combined_raster))
colnames(paired_values) <- c("RefugiaValue", "MaxFireSeverity")

# Keep only burnt cells (severity 2-5); unburnt (0/1) would skew the statistics.
paired_values <- paired_values %>%
  filter(!is.na(RefugiaValue), !is.na(MaxFireSeverity)) %>%
  mutate(RefugiaValue    = as.numeric(RefugiaValue),
         MaxFireSeverity = as.numeric(MaxFireSeverity)) %>%
  filter(MaxFireSeverity >= 2 & MaxFireSeverity <= 5)

# Keep an unfiltered copy (all bins) for the Kruskal-Wallis test.
all_bins_data <- paired_values

# Summary by refugia bin.
max_stats_by_refugia <- paired_values %>%
  group_by(RefugiaValue) %>%
  summarise(
    n_cells        = n(),
    mean_max_sev   = mean(MaxFireSeverity),
    median_max_sev = median(MaxFireSeverity),
    sd_max_sev     = sd(MaxFireSeverity),
    p95_max_sev    = quantile(MaxFireSeverity, 0.95),
    .groups = "drop"
  ) %>% arrange(RefugiaValue)

# --- 1. SPEARMAN'S RANK CORRELATION -----------------------------------------
# Tests whether higher refugia scores correspond to lower fire severity.
cat("\nRunning Spearman's Rank Correlation...\n")
spearman_test <- suppressWarnings(
  cor.test(paired_values$RefugiaValue, paired_values$MaxFireSeverity, method = "spearman")
)
rho_estimate    <- spearman_test$estimate
p_value_spearman <- spearman_test$p.value

# --- 2. KRUSKAL-WALLIS TEST (all refugia bins) -------------------------------
cat("Running Kruskal-Wallis Test...\n")
all_bins_data <- all_bins_data %>% mutate(RefugiaBin = factor(RefugiaValue))
kw_test <- kruskal.test(MaxFireSeverity ~ RefugiaBin, data = all_bins_data)

# Post-hoc pairwise Wilcoxon tests with Bonferroni correction.
cat("Running post-hoc pairwise comparisons...\n")
pairwise_res <- pairwise.wilcox.test(all_bins_data$MaxFireSeverity, all_bins_data$RefugiaBin,
                                     p.adjust.method = "bonferroni")

# ============================================================================
# 5. VISUALIZATIONS
# ============================================================================
cat("Creating visualizations...\n")
severity_labels <- c("2" = "Low", "3" = "Medium-Low", "4" = "Medium-High", "5" = "High")

# Plot 1: mean max severity by bin.
p1 <- ggplot(max_stats_by_refugia, aes(x = factor(RefugiaValue), y = mean_max_sev)) +
  geom_col(fill = "firebrick", alpha = 0.7) +
  geom_errorbar(aes(ymin = mean_max_sev - sd_max_sev, ymax = mean_max_sev + sd_max_sev), width = 0.2) +
  labs(title = "Mean Maximum Fire Severity per Refugia Bin",
       subtitle = "The highest severity experienced by a cell over the 7-year period",
       x = "Refugia Likelihood Bin", y = "Max Severity (0-5)") +
  theme_minimal()
ggsave(file.path(output_dir, "max_severity_by_refugia_bin.png"), p1, width = 10, height = 6, dpi = 300)

# Plot 2: mean max severity with SD bars (publication-ready; Figure 6).
cat("Creating mean and standard deviation plot...\n")
p2 <- ggplot(max_stats_by_refugia, aes(x = factor(RefugiaValue), y = mean_max_sev)) +
  geom_line(aes(group = 1), color = "#2C7BB6", linewidth = 1.5) +
  geom_point(color = "#2C7BB6", size = 4, shape = 16) +
  geom_errorbar(aes(ymin = mean_max_sev - sd_max_sev, ymax = mean_max_sev + sd_max_sev),
                width = 0.5, linewidth = 1.2, color = "#1B4F72") +
  scale_y_continuous(breaks = c(2, 3, 4, 5), labels = severity_labels[c("2", "3", "4", "5")], limits = c(1.9, 4.4)) +
  scale_x_discrete(labels = function(x) paste(x)) +
  geom_hline(yintercept = c(2, 3, 4, 5), linetype = "dashed", alpha = 0.3, color = "gray50") +
  labs(x = "Potential Habitat Refugia", y = "Maximum Observed Fire Severity") +
  theme_minimal(base_size = 14) +
  theme(plot.subtitle = element_text(hjust = 0.5, face = "italic", size = 12),
        axis.text = element_text(angle = 45, hjust = 1, size = 14),
        panel.grid.major.x = element_blank(),
        panel.border = element_rect(fill = NA, color = "gray30", linewidth = 0.8))
ggsave(file.path(output_dir, "max_severity_mean_SD_plot.png"), p2, width = 12, height = 7, dpi = 300)
ggsave(file.path(output_dir, "max_severity_mean_SD_plot.pdf"), p2, width = 12, height = 7)

# Plot 3: density comparison (Low vs High refugia).
p3 <- ggplot(paired_values %>% mutate(RefugiaGroup = case_when(RefugiaValue <= 6 ~ "Low (2-6)", RefugiaValue >= 15 ~ "High (15-20)", TRUE ~ NA_character_)) %>% filter(!is.na(RefugiaGroup)),
             aes(x = MaxFireSeverity, fill = RefugiaGroup)) +
  geom_density(alpha = 0.5) +
  scale_fill_manual(values = c("Low (2-6)" = "lightblue", "High (15-20)" = "darkred")) +
  labs(title = "Density of Maximum Severity: Low vs High Refugia",
       x = "Maximum Observed Severity", y = "Density") +
  theme_minimal()
ggsave(file.path(output_dir, "max_severity_density_comparison.png"), p3, width = 10, height = 6, dpi = 300)

# ============================================================================
# 6. OUTPUT & REPORTING
# ============================================================================
write_csv(max_stats_by_refugia, file.path(output_dir, "max_severity_stats_by_refugia_bin.csv"))

cat("\n", rep("=", 70), "\n", sep = "")
cat("ANALYSIS COMPLETE\n")

cat(sprintf("\n--- Spearman's Rank Correlation Results ---\n"))
cat(sprintf("Correlation (rho): %.4f\n", rho_estimate))
cat(sprintf("P-value: %s\n", format.pval(p_value_spearman, digits = 3)))
if (rho_estimate < -0.1) {
  cat("Interpretation: Negative correlation indicates higher refugia scores are associated with lower fire severity.\n")
} else if (rho_estimate > 0.1) {
  cat("Interpretation: Positive/No correlation found (higher refugia does not necessarily mean lower severity).\n")
} else {
  cat("Interpretation: Weak or no linear relationship detected.\n")
}

cat(sprintf("\n--- Kruskal-Wallis Test (All Refugia Bins) ---\n"))
cat(sprintf("Chi-squared statistic: %.4f\n", kw_test$statistic))
cat(sprintf("Degrees of freedom: %d\n", kw_test$parameter))
cat(sprintf("P-value: %s\n", format.pval(kw_test$p.value, digits = 6)))

if (kw_test$p.value < 0.05) {
  cat("\nResult: SIGNIFICANT - There are differences in Max Fire Severity across refugia bins.\n")
  p_mat <- pairwise_res$p.value
  if (is.null(p_mat) || nrow(p_mat) == 0) stop("Error: Pairwise comparison matrix is empty.")

  comparisons <- as.data.frame(as.table(p_mat))
  colnames(comparisons) <- c("Group1", "Group2", "p_adj")
  comparisons[, 1:2] <- lapply(comparisons[1:2], as.character)

  sig_pairs <- comparisons[comparisons$Group1 < comparisons$Group2 & comparisons$p_adj < 0.05, ]
  n_bins      <- nrow(p_mat)
  total_comps <- choose(n_bins, 2)

  if (nrow(sig_pairs) == 0) {
    cat("  No significant pairwise differences after Bonferroni correction.\n")
  } else {
    cat("\nSignificant Pairwise Comparisons (Bonferroni-adjusted, p < 0.05):\n")
    for (i in seq_len(nrow(sig_pairs))) {
      cat(sprintf("  %s vs %s: p.adj = %.4e\n", sig_pairs$Group1[i], sig_pairs$Group2[i], sig_pairs$p_adj[i]))
    }
    cat(sprintf("\nTotal: %d out of %d comparisons were significant.\n", nrow(sig_pairs), total_comps))
  }
} else {
  cat("\nResult: NOT SIGNIFICANT - No evidence of differences in Max Fire Severity across refugia bins.\n")
}

# Save the full pairwise comparison matrix (upper triangle, unique pairs).
p_mat <- pairwise_res$p.value
idx   <- which(upper.tri(p_mat), arr.ind = TRUE)
pairwise_df <- data.frame(
  Bin_1              = rownames(p_mat)[idx[, 1]],
  Bin_2              = colnames(p_mat)[idx[, 2]],
  p_value_adjusted   = p_mat[idx],
  stringsAsFactors   = FALSE
)
pairwise_df <- pairwise_df[order(pairwise_df$Bin_1, pairwise_df$Bin_2), ]
write_csv(pairwise_df, file.path(output_dir, "pairwise_wilcox_comparisons.csv"))

cat(rep("=", 70), "\n", sep = "")
cat("Results saved in:", output_dir, "\n")
