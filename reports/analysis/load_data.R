# ============================================================================
# load_data.R — Data loading and preparation functions
# ============================================================================
# Sources config.R, connects to DuckDB, and provides helper functions.
# All other analysis scripts source this file.

# Source config.R (works from project root, reports/, or reports/analysis/)
for (.p in c("config.R", "analysis/config.R", "reports/analysis/config.R")) {
  if (file.exists(.p)) { source(.p); break }
}

suppressPackageStartupMessages({
  library(DBI)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

HAS_DUCKDB <- requireNamespace("duckdb", quietly = TRUE)
if (HAS_DUCKDB) {
  suppressPackageStartupMessages(library(duckdb))
} else {
  message("duckdb R package not available — using CSV fallback")
}

# ── Database Connection ──
# Falls back to CSV if DuckDB version is incompatible
USE_CSV_FALLBACK <- FALSE

connect_db <- function(db_path = DB_PATH) {
  if (!HAS_DUCKDB) {
    message("Using CSV fallback (duckdb not installed)")
    USE_CSV_FALLBACK <<- TRUE
    return(NULL)
  }
  tryCatch({
    con <- dbConnect(duckdb(), dbdir = db_path, read_only = TRUE)
    dbGetQuery(con, "SELECT 1")
    con
  }, error = function(e) {
    warning("DuckDB connection failed: ", e$message,
            "\nFalling back to CSV files in ", TABLE_DIR)
    USE_CSV_FALLBACK <<- TRUE
    NULL
  })
}

# ── Load experiment_panel ──
load_panel <- function(con, experiment_ids = EXPERIMENT_IDS) {
  # CSV fallback
  csv_path <- file.path(TABLE_DIR, "calibration_panel.csv")
  if (is.null(con) && file.exists(csv_path)) {
    message("Loading panel from CSV fallback: ", csv_path)
    df <- read.csv(csv_path)
    if (!is.null(experiment_ids)) {
      df <- df[df$experiment_id %in% experiment_ids, ]
    }
    return(as_tibble(df))
  }

  if (is.null(experiment_ids)) {
    df <- dbGetQuery(con, "SELECT * FROM experiment_panel")
  } else {
    ids <- paste0("'", experiment_ids, "'", collapse = ", ")
    df <- dbGetQuery(con, paste0(
      "SELECT * FROM experiment_panel WHERE experiment_id IN (", ids, ")"
    ))
  }
  as_tibble(df)
}

# ── Load experiment_tenant_snapshot (if available) ──
load_tenant_snapshots <- function(con, experiment_ids = EXPERIMENT_IDS) {
  # CSV fallback
  csv_path <- file.path(TABLE_DIR, "calibration_tenant_snapshots.csv")
  if (is.null(con) && file.exists(csv_path)) {
    message("Loading tenant snapshots from CSV fallback: ", csv_path)
    df <- read.csv(csv_path)
    if (!is.null(experiment_ids)) {
      df <- df[df$experiment_id %in% experiment_ids, ]
    }
    if (nrow(df) == 0) return(NULL)
    return(as_tibble(df))
  }
  if (is.null(con)) return(NULL)
  tables <- dbListTables(con)
  if (!"experiment_tenant_snapshot" %in% tables) {
    message("experiment_tenant_snapshot table not found — skipping tenant-level analysis")
    return(NULL)
  }
  if (is.null(experiment_ids)) {
    df <- dbGetQuery(con, "SELECT * FROM experiment_tenant_snapshot")
  } else {
    ids <- paste0("'", experiment_ids, "'", collapse = ", ")
    df <- dbGetQuery(con, paste0(
      "SELECT * FROM experiment_tenant_snapshot WHERE experiment_id IN (", ids, ")"
    ))
  }
  if (nrow(df) == 0) {
    message("experiment_tenant_snapshot is empty — skipping tenant-level analysis")
    return(NULL)
  }
  as_tibble(df)
}

# ── Load tenant_history (for income distribution, any run) ──
load_tenant_history <- function(con, run_id = NULL, timestep = 0) {
  # CSV fallback
  csv_path <- file.path(TABLE_DIR, "calibration_tenants.csv")
  if (is.null(con) && file.exists(csv_path)) {
    message("Loading tenant history from CSV fallback: ", csv_path)
    return(as_tibble(read.csv(csv_path)))
  }

  if (is.null(run_id)) {
    df <- dbGetQuery(con, paste0(
      "SELECT * FROM tenant_history WHERE timestep = ", timestep,
      " LIMIT 10000"
    ))
  } else {
    df <- dbGetQuery(con, paste0(
      "SELECT * FROM tenant_history WHERE run_id = ", run_id,
      " AND timestep = ", timestep
    ))
  }
  as_tibble(df)
}

# ── Load run configs (maps experiment_id → swept economic parameters) ──
load_run_configs <- function(con) {
  if (is.null(con)) return(NULL)
  tables <- dbListTables(con)
  if (!"run_configs" %in% tables) {
    message("run_configs table not found — config params won't be available for regressions")
    return(NULL)
  }
  dbGetQuery(con, "SELECT * FROM run_configs") |> as_tibble()
}

# ── Prepare panel data with computed columns ──
prep_panel <- function(df, run_configs = NULL) {
  # Join swept parameters from run_configs if available
  if (!is.null(run_configs)) {
    # Avoid column collisions — run_configs has num_landlords and seed too
    config_cols <- run_configs |>
      select(experiment_id, marginal_cost, moving_cost,
             lease_term_months, excess_supply_ratio, price_sensitivity,
             incumbency_bonus, outside_option_quality, city)
    df <- df |> left_join(config_cols, by = "experiment_id")
  }

  # Use per-row marginal_cost if joined, otherwise fall back to global constant
  df |>
    mutate(
      mc              = if ("marginal_cost" %in% names(.)) marginal_cost else MARGINAL_COST,
      rl_agent        = as.integer(condition == "control"),
      log_price       = log(price),
      log_N           = log(num_landlords),
      N_factor        = factor(num_landlords),
      markup          = (price - mc) / mc,
      lerner_index    = (price - mc) / price,
      condition_label = factor(
        condition,
        levels = names(CONDITION_LABELS),
        labels = CONDITION_LABELS
      )
    )
}

# ── Prepare tenant snapshot data ──
prep_tenants <- function(df) {
  if (is.null(df)) return(NULL)
  df |>
    mutate(
      rent_burden    = ifelse(income > 0, (current_rent * 12) / income, NA_real_),
      cost_burdened  = rent_burden > AFFORDABILITY_SOFT,
      severe_burden  = rent_burden > AFFORDABILITY_HARD,
      housed         = landlord_id >= 0,
      income_quintile = ntile(income, 5),
      condition_label = factor(
        condition,
        levels = names(CONDITION_LABELS),
        labels = CONDITION_LABELS
      )
    )
}

# ============================================================================
# Two-level aggregation helpers
# ============================================================================
# Each experiment_id is one independent training run (one training seed).
# Within a run, eval episodes share the same trained model and are NOT
# independent. The true unit of replication is the experiment_id.
#
# Pattern: collapse within experiment_id first, then compute statistics
# across experiment_ids for proper standard errors.
# ============================================================================

#' Aggregate a time-series variable with proper two-level SEs.
#'
#' Step 1: mean within each (condition, experiment_id, timestep)
#' Step 2: mean and SE across experiment_ids
#'
#' @param df Panel dataframe with columns: condition, experiment_id, timestep, and `var`
#' @param var Unquoted column name to aggregate
#' @return Tibble with condition, timestep, mean_val, se_val, ci_lo, ci_hi, n_runs
agg_ts <- function(df, var) {
  var_sym <- rlang::ensym(var)

  # Step 1: collapse within each run
  run_means <- df |>
    group_by(condition, experiment_id, timestep) |>
    summarise(run_mean = mean(!!var_sym, na.rm = TRUE), .groups = "drop")

  # Step 2: across-run statistics
  run_means |>
    group_by(condition, timestep) |>
    summarise(
      mean_val = mean(run_mean, na.rm = TRUE),
      se_val   = sd(run_mean, na.rm = TRUE) / sqrt(n()),
      n_runs   = n(),
      .groups  = "drop"
    ) |>
    mutate(
      ci_lo = mean_val - qt(0.975, pmax(n_runs - 1, 1)) * se_val,
      ci_hi = mean_val + qt(0.975, pmax(n_runs - 1, 1)) * se_val
    )
}

#' Count the number of independent runs in the panel.
n_runs <- function(df) {
  length(unique(df$experiment_id))
}

# ── Publication-quality ggplot2 theme ──
theme_pub <- function(base_size = 12) {
  theme_minimal(base_size = base_size) %+replace%
    theme(
      plot.title       = element_text(face = "bold", size = rel(1.2), hjust = 0),
      plot.subtitle    = element_text(color = "grey40", hjust = 0),
      plot.caption     = element_text(color = "grey50", size = rel(0.8), hjust = 1),
      axis.title       = element_text(face = "bold"),
      legend.position  = "bottom",
      legend.title     = element_text(face = "bold"),
      panel.grid.minor = element_blank(),
      strip.text       = element_text(face = "bold")
    )
}

# ── Helper: save a ggplot ──
save_fig <- function(p, filename, width = PLOT_WIDTH, height = PLOT_HEIGHT,
                     dpi = PLOT_DPI) {
  filepath <- file.path(FIG_DIR, filename)
  ggsave(filepath, plot = p, width = width, height = height, dpi = dpi,
         bg = "white")
  message("Saved: ", filepath)
}

# ── Helper: save a table object ──
save_table <- function(obj, filename) {
  filepath <- file.path(TABLE_DIR, filename)
  saveRDS(obj, filepath)
  message("Saved: ", filepath)
}

message("load_data.R ready | DB: ", DB_PATH,
        " | Experiments: ",
        if (is.null(EXPERIMENT_IDS)) "ALL" else paste(EXPERIMENT_IDS, collapse = ", "),
        " | Two-level aggregation: cluster by experiment_id (training seed)")
