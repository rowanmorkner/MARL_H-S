# ============================================================================
# config.R — Single configuration file for all analysis scripts
# ============================================================================
# Change DB_PATH and EXPERIMENT_IDS when new data arrives.
# Everything else can stay as-is.

PROJECT_ROOT <- "/home/rowan/githuball/MARL_H-S"

# ── Data Source ──
# Point to the DuckDB file containing experiment_panel data.
# For calibration: all_experiments.duckdb (has old two-level runs)
# For final results: swap to the new sweep DB path
DB_PATH <- file.path(PROJECT_ROOT, "results/all_experiments.duckdb")

# Which experiment(s) to analyze.
# Set to NULL to use ALL experiments in the database.
# Set to a character vector to filter specific experiments.
# Set to NULL to use ALL experiments in the database (recommended for sweeps).
# Set to a character vector to filter specific experiments.
EXPERIMENT_IDS <- NULL

# ── Economic Parameters ──
MARGINAL_COST       <- 350.0
AFFORDABILITY_SOFT  <- 0.30
AFFORDABILITY_HARD  <- 0.50
INITIAL_RENT        <- 800.0

# ── Output Directories ──
FIG_DIR   <- file.path(PROJECT_ROOT, "reports/figures")
TABLE_DIR <- file.path(PROJECT_ROOT, "reports/tables")

dir.create(FIG_DIR, showWarnings = FALSE, recursive = TRUE)
dir.create(TABLE_DIR, showWarnings = FALSE, recursive = TRUE)

# ── Plot Theme ──
# Consistent publication-quality defaults for all figures
PLOT_WIDTH  <- 10
PLOT_HEIGHT <- 6
PLOT_DPI    <- 300

# Color palette: colorblind-safe
COLOR_CONTROL   <- "#2166AC"  # blue
COLOR_TREATMENT <- "#B2182B"  # red
COLOR_PALETTE   <- c("control" = COLOR_CONTROL, "treatment" = COLOR_TREATMENT)

CONDITION_LABELS <- c("control" = "Independent Pricing (IPPO)",
                      "treatment" = "Hub-Coordinated Pricing")
