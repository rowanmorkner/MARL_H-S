# ============================================================================
# 01_summary_stats.R — Table 1: Summary Statistics by Condition
# ============================================================================
# Two-level aggregation: collapse within experiment_id (training seed),
# then compute mean ± SE across seeds. This avoids understating SEs by
# treating correlated within-run observations as independent.
#
# Run standalone: Rscript reports/analysis/01_summary_stats.R
# Outputs:  reports/tables/table1a_market_summary.rds
#           reports/tables/table1c_hub_summary.rds

# Source load_data.R (works from project root, reports/, or reports/analysis/)
for (.p in c("load_data.R", "analysis/load_data.R", "reports/analysis/load_data.R")) {
  if (file.exists(.p)) { source(.p); break }
}

con <- connect_db()
panel <- load_panel(con) |> prep_panel()
tenants <- load_tenant_snapshots(con) |> prep_tenants()
if (!is.null(con)) dbDisconnect(con)

nr <- n_runs(panel)
cat(sprintf("\nIndependent training runs (seeds): %d\n", nr))

# ── Panel A: Market-Level Statistics (two-level aggregation) ──
# Step 1: run-level means (collapse episodes, landlords, timesteps within each run)
run_level_a <- panel |>
  group_by(condition_label, experiment_id) |>
  summarise(
    mean_price     = mean(price, na.rm = TRUE),
    mean_occupancy = mean(occupancy, na.rm = TRUE),
    mean_revenue   = mean(revenue, na.rm = TRUE),
    mean_profit    = mean(profit, na.rm = TRUE),
    mean_vacancy   = mean(vacancy_rate, na.rm = TRUE),
    mean_markup    = mean(lerner_index, na.rm = TRUE),
    mean_moves     = mean(moves, na.rm = TRUE),
    .groups = "drop"
  )

# Step 2: across-run summary
fmt_mean_se <- function(x) {
  m <- mean(x, na.rm = TRUE)
  se <- sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x)))
  sprintf("%.2f (%.2f)", m, se)
}

panel_a <- run_level_a |>
  group_by(Condition = condition_label) |>
  summarise(
    `Mean Price ($)`          = fmt_mean_se(mean_price),
    `Mean Occupancy`          = fmt_mean_se(mean_occupancy),
    `Mean Revenue ($)`        = fmt_mean_se(mean_revenue),
    `Mean Profit ($)`         = fmt_mean_se(mean_profit),
    `Mean Vacancy Rate`       = fmt_mean_se(mean_vacancy),
    `Mean Markup (Lerner)`    = fmt_mean_se(mean_markup),
    `Mean Moves (per period)` = fmt_mean_se(mean_moves),
    `N (runs)`                = n(),
    .groups = "drop"
  )

# ── Panel B: Tenant-Level Statistics (two-level) ──
if (!is.null(tenants)) {
  run_level_b <- tenants |>
    filter(timestep > 0) |>
    group_by(condition_label, experiment_id) |>
    summarise(
      mean_income      = mean(income, na.rm = TRUE),
      mean_rent        = mean(current_rent[current_rent > 0], na.rm = TRUE),
      mean_burden      = mean(rent_burden, na.rm = TRUE),
      pct_burdened     = mean(cost_burdened, na.rm = TRUE) * 100,
      pct_severe       = mean(severe_burden, na.rm = TRUE) * 100,
      homelessness_pct = (1 - mean(housed, na.rm = TRUE)) * 100,
      mean_elasticity  = mean(elasticity, na.rm = TRUE),
      .groups = "drop"
    )

  panel_b <- run_level_b |>
    group_by(Condition = condition_label) |>
    summarise(
      `Mean Income ($)`              = fmt_mean_se(mean_income),
      `Mean Rent ($)`                = fmt_mean_se(mean_rent),
      `Mean Rent Burden`             = fmt_mean_se(mean_burden),
      `% Cost-Burdened (>30%)`       = fmt_mean_se(pct_burdened),
      `% Severely Burdened (>50%)`   = fmt_mean_se(pct_severe),
      `Homelessness Rate (%)`        = fmt_mean_se(homelessness_pct),
      `Mean Elasticity`              = fmt_mean_se(mean_elasticity),
      `N (runs)`                     = n(),
      .groups = "drop"
    )
} else {
  panel_b <- NULL
}

# ── Transpose for presentation (variables as rows) ──
transpose_summary <- function(df) {
  conditions <- df$Condition
  df |>
    select(-Condition) |>
    t() |>
    as.data.frame() |>
    setNames(conditions) |>
    tibble::rownames_to_column("Variable")
}

table1_a <- transpose_summary(panel_a)

# ── Format with knitr::kable ──
format_table <- function(df, caption, note) {
  tbl <- knitr::kable(df, caption = caption, format = "pipe",
                      align = c("l", rep("r", ncol(df) - 1)))
  paste0(tbl, "\n\n*Note:* ", note, "\n")
}

tbl_a <- format_table(
  table1_a,
  caption = "Table 1, Panel A: Market-Level Summary Statistics by Pricing Regime",
  note = paste(
    "Values are run-level means (SE across runs in parentheses).",
    "Each run = one independent training seed.",
    sprintf("N = %d independent runs.", nr),
    "Markup computed as Lerner Index: (Price - MC) / Price, where MC =",
    MARGINAL_COST, "USD/month."
  )
)

if (!is.null(panel_b)) {
  table1_b <- transpose_summary(panel_b)
  tbl_b <- format_table(
    table1_b,
    caption = "Table 1, Panel B: Tenant-Level Summary Statistics by Pricing Regime",
    note = paste(
      "Values are run-level means (SE across runs in parentheses).",
      sprintf("N = %d independent runs.", nr),
      "Rent burden = (annual rent) / income. Cost-burdened threshold:",
      AFFORDABILITY_SOFT * 100, "%."
    )
  )
} else {
  tbl_b <- NULL
}

# ── Hub compliance summary (treatment only, two-level) ──
hub_rows <- panel |> filter(condition == "treatment", !is.na(complied))
if (nrow(hub_rows) > 0) {
  run_level_hub <- hub_rows |>
    group_by(experiment_id) |>
    summarise(
      mean_compliance = mean(complied, na.rm = TRUE),
      mean_hub_reward = mean(hub_reward, na.rm = TRUE),
      mean_rec_price  = mean(hub_recommended_price, na.rm = TRUE),
      mean_act_price  = mean(price, na.rm = TRUE),
      .groups = "drop"
    )

  hub_summary <- run_level_hub |>
    summarise(
      `Mean Compliance Rate`        = fmt_mean_se(mean_compliance),
      `Mean Hub Reward`             = fmt_mean_se(mean_hub_reward),
      `Mean Recommended Price ($)`  = fmt_mean_se(mean_rec_price),
      `Mean Actual Price ($)`       = fmt_mean_se(mean_act_price),
      `N (runs)`                    = n()
    )

  hub_tbl <- hub_summary |>
    knitr::kable(caption = "Table 1, Panel C: Hub Coordination Statistics (Treatment Only)",
                 format = "pipe")
  hub_tbl <- paste0(hub_tbl,
    "\n\n*Note:* ",
    "Values are run-level means (SE across runs in parentheses). ",
    sprintf("N = %d independent runs. ", nrow(run_level_hub)),
    "Compliance = fraction of periods where landlord exactly matched hub recommendation.\n")
} else {
  hub_tbl <- NULL
}

# ── Save outputs ──
save_table(tbl_a, "table1a_market_summary.rds")
if (!is.null(tbl_b)) save_table(tbl_b, "table1b_tenant_summary.rds")
if (!is.null(hub_tbl)) save_table(hub_tbl, "table1c_hub_summary.rds")
save_table(table1_a, "table1a_data.rds")

# ── T-test on run-level price means ──
if (length(unique(panel$condition)) == 2) {
  # Aggregate to run-level means first
  run_prices <- panel |>
    group_by(condition, experiment_id) |>
    summarise(mean_price = mean(price, na.rm = TRUE), .groups = "drop")

  ctrl_run_prices <- run_prices |> filter(condition == "control") |> pull(mean_price)
  treat_run_prices <- run_prices |> filter(condition == "treatment") |> pull(mean_price)

  tt <- t.test(treat_run_prices, ctrl_run_prices)

  cat("\n── Price Difference T-Test (run-level means) ──\n")
  cat(sprintf("Control mean:   $%.2f (N=%d runs)\n", tt$estimate[2], length(ctrl_run_prices)))
  cat(sprintf("Treatment mean: $%.2f (N=%d runs)\n", tt$estimate[1], length(treat_run_prices)))
  cat(sprintf("Difference:     $%.2f\n", tt$estimate[1] - tt$estimate[2]))
  cat(sprintf("t = %.3f, df = %.1f, p = %.4f\n", tt$statistic, tt$parameter, tt$p.value))

  save_table(tt, "price_ttest.rds")
}

message("\n01_summary_stats.R complete.")
