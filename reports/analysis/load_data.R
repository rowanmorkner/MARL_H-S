# ============================================================================
# load_data.R — Data loading and preparation functions
# ============================================================================
# Sources config.R, connects to DuckDB, and provides helper functions.
# All other analysis scripts source this file.
#
# IMPORTANT: With 64M+ panel rows, queries filter in SQL before loading.
# Never do SELECT * FROM experiment_panel without a WHERE clause.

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
    warning("DuckDB connection failed: ", e$message)
    USE_CSV_FALLBACK <<- TRUE
    NULL
  })
}

# ── Load steady-state panel (timestep >= ss_start) ──
# Filters in SQL to avoid loading 64M rows. Joins run_configs for swept params.
load_steady_panel <- function(con, ss_start = 120) {
  query <- sprintf("
    SELECT p.experiment_id, p.episode_id, p.timestep, p.landlord_id,
           p.condition, p.price, p.occupancy, p.revenue, p.profit,
           p.vacancy_rate, p.market_mean_price, p.moves, p.expiry_risk,
           p.num_landlords, p.seed,
           c.marginal_cost, c.moving_cost, c.lease_term_months,
           c.excess_supply_ratio, c.price_sensitivity, c.incumbency_bonus,
           c.city
    FROM experiment_panel p
    LEFT JOIN run_configs c ON p.experiment_id = c.experiment_id
    WHERE p.timestep >= %d
  ", ss_start)
  dbGetQuery(con, query) |> as_tibble()
}

# ── Load time-series panel (all timesteps, aggregated per experiment × timestep) ──
# Returns run-level mean prices by timestep for time-series plots.
load_ts_panel <- function(con) {
  query <- "
    SELECT experiment_id, condition, num_landlords, timestep,
           AVG(price) AS mean_price,
           AVG(occupancy) AS mean_occupancy,
           AVG(vacancy_rate) AS mean_vacancy,
           AVG(profit) AS mean_profit,
           AVG(revenue) AS mean_revenue
    FROM experiment_panel
    GROUP BY experiment_id, condition, num_landlords, timestep
  "
  dbGetQuery(con, query) |> as_tibble()
}

# ── Load run configs ──
load_run_configs <- function(con) {
  if (is.null(con)) return(NULL)
  tables <- dbListTables(con)
  if (!"run_configs" %in% tables) {
    message("run_configs table not found")
    return(NULL)
  }
  dbGetQuery(con, "SELECT * FROM run_configs") |> as_tibble()
}

# ── Load tenant snapshots (aggregated in SQL — 14B rows too large for R) ──
load_tenant_summary <- function(con, ss_start = 120) {
  if (is.null(con)) return(NULL)
  tables <- dbListTables(con)
  if (!"experiment_tenant_snapshot" %in% tables) {
    message("experiment_tenant_snapshot not found — skipping tenant analysis")
    return(NULL)
  }
  query <- sprintf("
    SELECT experiment_id, condition,
           AVG(income) AS mean_income,
           AVG(CASE WHEN current_rent > 0 THEN current_rent END) AS mean_rent,
           AVG(CASE WHEN income > 0 THEN (current_rent * 12.0) / income END) AS mean_rent_burden,
           AVG(CASE WHEN income > 0 AND (current_rent * 12.0) / income > %.2f THEN 1.0 ELSE 0.0 END) AS pct_cost_burdened,
           AVG(CASE WHEN income > 0 AND (current_rent * 12.0) / income > %.2f THEN 1.0 ELSE 0.0 END) AS pct_severe_burden,
           AVG(CASE WHEN landlord_id < 0 THEN 1.0 ELSE 0.0 END) AS homelessness_rate,
           AVG(elasticity) AS mean_elasticity
    FROM experiment_tenant_snapshot
    WHERE timestep >= %d
    GROUP BY experiment_id, condition
  ", AFFORDABILITY_SOFT, AFFORDABILITY_HARD, ss_start)

  tryCatch({
    dbGetQuery(con, query) |> as_tibble()
  }, error = function(e) {
    message("Tenant query failed (table may be too large): ", e$message)
    NULL
  })
}

# ── Prepare panel data with computed columns ──
prep_panel <- function(df) {
  # marginal_cost comes from the SQL join with run_configs
  df |>
    mutate(
      mc              = ifelse("marginal_cost" %in% names(df), marginal_cost, MARGINAL_COST),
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

# ============================================================================
# Two-level aggregation helpers
# ============================================================================

#' Aggregate a time-series variable with proper two-level SEs.
agg_ts <- function(df, var) {
  var_sym <- rlang::ensym(var)

  run_means <- df |>
    group_by(condition, experiment_id, timestep) |>
    summarise(run_mean = mean(!!var_sym, na.rm = TRUE), .groups = "drop")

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

save_fig <- function(p, filename, width = PLOT_WIDTH, height = PLOT_HEIGHT,
                     dpi = PLOT_DPI) {
  filepath <- file.path(FIG_DIR, filename)
  ggsave(filepath, plot = p, width = width, height = height, dpi = dpi,
         bg = "white")
  message("Saved: ", filepath)
}

save_table <- function(obj, filename) {
  filepath <- file.path(TABLE_DIR, filename)
  saveRDS(obj, filepath)
  message("Saved: ", filepath)
}

message("load_data.R ready | DB: ", DB_PATH,
        " | Experiments: ",
        if (is.null(EXPERIMENT_IDS)) "ALL" else paste(EXPERIMENT_IDS, collapse = ", "))
