# ============================================================================
# 01_summary_stats.R — Table 1: Summary Statistics by Agent Type and N
# ============================================================================
# Two-level aggregation: collapse within experiment_id (training seed),
# then compute mean ± SE across seeds.
#
# Run standalone: Rscript reports/analysis/01_summary_stats.R
# Outputs:  reports/tables/table1a_market_summary.rds
#           reports/tables/table1b_tenant_summary.rds

for (.p in c("load_data.R", "analysis/load_data.R", "reports/analysis/load_data.R")) {
  if (file.exists(.p)) { source(.p); break }
}

con <- connect_db()
panel <- load_steady_panel(con) |> prep_panel()
tenant_summary <- load_tenant_summary(con)
if (!is.null(con)) dbDisconnect(con)

nr <- n_runs(panel)
cat(sprintf("\nSteady-state panel: %s rows, %d independent runs\n",
            format(nrow(panel), big.mark = ","), nr))

# ── Panel A: Market-Level Statistics by Agent Type and N ──
run_level_a <- panel |>
  group_by(condition_label, N_factor, experiment_id) |>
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

fmt_mean_se <- function(x) {
  m <- mean(x, na.rm = TRUE)
  se <- sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x)))
  sprintf("%.2f (%.2f)", m, se)
}

panel_a <- run_level_a |>
  group_by(Condition = condition_label, N = N_factor) |>
  summarise(
    `Mean Price ($)`          = fmt_mean_se(mean_price),
    `Mean Occupancy`          = fmt_mean_se(mean_occupancy),
    `Mean Profit ($)`         = fmt_mean_se(mean_profit),
    `Mean Vacancy Rate`       = fmt_mean_se(mean_vacancy),
    `Mean Markup (Lerner)`    = fmt_mean_se(mean_markup),
    `Runs`                    = n(),
    .groups = "drop"
  )

# ── Panel B: Tenant-Level Statistics (pre-aggregated in SQL) ──
if (!is.null(tenant_summary) && nrow(tenant_summary) > 0) {
  panel_b <- tenant_summary |>
    mutate(
      condition_label = factor(condition,
        levels = names(CONDITION_LABELS), labels = CONDITION_LABELS)
    ) |>
    group_by(Condition = condition_label) |>
    summarise(
      `Mean Income ($)`            = fmt_mean_se(mean_income),
      `Mean Rent ($)`              = fmt_mean_se(mean_rent),
      `Mean Rent Burden`           = fmt_mean_se(mean_rent_burden),
      `% Cost-Burdened (>30%)`     = fmt_mean_se(pct_cost_burdened * 100),
      `% Severely Burdened (>50%)` = fmt_mean_se(pct_severe_burden * 100),
      `Homelessness Rate (%)`      = fmt_mean_se(homelessness_rate * 100),
      `Mean Elasticity`            = fmt_mean_se(mean_elasticity),
      `Runs`                       = n(),
      .groups = "drop"
    )
} else {
  panel_b <- NULL
}

# ── Format tables ──
format_table <- function(df, caption, note) {
  tbl <- knitr::kable(df, caption = caption, format = "pipe",
                      align = c("l", rep("r", ncol(df) - 1)))
  paste0(tbl, "\n\n*Note:* ", note, "\n")
}

tbl_a <- format_table(
  panel_a,
  caption = "Table 1, Panel A: Market-Level Summary Statistics by Agent Type and N",
  note = paste(
    "Values are run-level means (SE across runs in parentheses).",
    sprintf("N = %d independent runs.", nr),
    "Steady state = last 120 months of 240-month evaluation.",
    "Lerner Index = (Price - MC) / Price."
  )
)

save_table(tbl_a, "table1a_market_summary.rds")
save_table(panel_a, "table1a_data.rds")
if (!is.null(panel_b)) {
  tbl_b <- format_table(
    panel_b,
    caption = "Table 1, Panel B: Tenant-Level Summary Statistics by Agent Type",
    note = paste(
      "Values are run-level means (SE across runs).",
      sprintf("N = %d independent runs.", nr)
    )
  )
  save_table(tbl_b, "table1b_tenant_summary.rds")
}

# ── T-test: PPO vs Baseline ──
if (all(c("control", "baseline") %in% unique(panel$condition))) {
  run_prices <- panel |>
    group_by(condition, experiment_id) |>
    summarise(mean_price = mean(price, na.rm = TRUE), .groups = "drop")

  ippo_prices     <- run_prices |> filter(condition == "control") |> pull(mean_price)
  baseline_prices <- run_prices |> filter(condition == "baseline") |> pull(mean_price)

  tt <- t.test(ippo_prices, baseline_prices)
  cat("\n── Price Difference T-Test (PPO vs Baseline) ──\n")
  cat(sprintf("PPO mean:      $%.2f (N=%d)\n", tt$estimate[1], length(ippo_prices)))
  cat(sprintf("Baseline mean: $%.2f (N=%d)\n", tt$estimate[2], length(baseline_prices)))
  cat(sprintf("Difference:    $%.2f\n", tt$estimate[1] - tt$estimate[2]))
  cat(sprintf("t = %.3f, df = %.1f, p = %.4f\n", tt$statistic, tt$parameter, tt$p.value))
  save_table(tt, "price_ttest.rds")
}

message("\n01_summary_stats.R complete.")
