# ============================================================================
# 03_regressions.R — Regression tables for IPPO collusion study
# ============================================================================
# All regressions cluster standard errors at the experiment_id level
# (= training seed), NOT at episode_id. Episodes within the same experiment
# share the same trained model and are not independent.
#
# Key variables:
#   rl_agent = 1 if PPO-trained agents, 0 if OccupancyRuleAgent baseline
#   log_N    = log(num_landlords), captures market concentration effect
#   rl_agent × log_N = whether RL pricing premium varies with market size
#
# Run standalone: Rscript reports/analysis/03_regressions.R
# Outputs:
#   reports/tables/table2_price_regressions.rds   (price × market structure)
#   reports/tables/table3_welfare_regressions.rds  (welfare outcomes)
#   reports/tables/table4_collusion_indicators.rds (collusion evidence by N)
#   reports/tables/table5_elasticity.rds           (elasticity by quintile)

# Source load_data.R (works from project root, reports/, or reports/analysis/)
for (.p in c("load_data.R", "analysis/load_data.R", "reports/analysis/load_data.R")) {
  if (file.exists(.p)) { source(.p); break }
}

library(fixest)
library(modelsummary)

con <- connect_db()
run_configs <- load_run_configs(con)
panel <- load_panel(con) |> prep_panel(run_configs)
tenants <- load_tenant_snapshots(con) |> prep_tenants()
if (!is.null(con)) dbDisconnect(con)

nr <- n_runs(panel)
cat(sprintf("\nIndependent training runs (seeds): %d\n", nr))

# Ensure factor types for FE
panel <- panel |>
  mutate(
    landlord_fe = factor(landlord_id),
    episode_fe  = factor(paste(experiment_id, episode_id, sep = "_"))
  )


# ============================================================================
# Table 2: Price Regressions — Market Structure and Economic Parameters
# ============================================================================
cat("\n── Table 2: Price Regressions (clustered at experiment_id) ──\n")

# Use steady-state data only (last 120 of 240 months)
max_t <- max(panel$timestep)
ss_start <- max(0, max_t - 120)
steady <- panel |> filter(timestep >= ss_start)

has_configs <- "marginal_cost" %in% names(panel)

# Model 1: RL agent effect only
m1 <- feols(log_price ~ rl_agent,
            data = steady, cluster = ~experiment_id)

# Model 2: RL agent + market structure
m2 <- feols(log_price ~ rl_agent + log_N + timestep | landlord_fe,
            data = steady, cluster = ~experiment_id)

# Model 3: RL agent × N interaction
m3 <- feols(log_price ~ rl_agent * log_N + timestep | landlord_fe + episode_fe,
            data = steady, cluster = ~experiment_id)

if (has_configs) {
  # Model 4: Full model with economic parameters (IPPO only)
  m4 <- feols(log_price ~ log_N + log(marginal_cost) + log(moving_cost) +
                factor(lease_term_months) + excess_supply_ratio +
                price_sensitivity + timestep |
                landlord_fe + episode_fe,
              data = steady |> filter(rl_agent == 1), cluster = ~experiment_id)

  # Model 5: Full model with all params + RL interaction
  m5 <- feols(log_price ~ rl_agent * log_N + log(marginal_cost) + log(moving_cost) +
                factor(lease_term_months) + excess_supply_ratio +
                price_sensitivity + timestep |
                landlord_fe + episode_fe,
              data = steady, cluster = ~experiment_id)

  price_models <- list(
    "(1)" = m1, "(2)" = m2, "(3)" = m3, "(4) IPPO" = m4, "(5)" = m5
  )

  coef_map <- c(
    "rl_agent"                   = "RL Agent (PPO)",
    "log_N"                      = "log(N Landlords)",
    "rl_agent:log_N"             = "RL Agent x log(N)",
    "log(marginal_cost)"         = "log(Marginal Cost)",
    "log(moving_cost)"           = "log(Moving Cost)",
    "factor(lease_term_months)6" = "Lease = 6 months",
    "factor(lease_term_months)12"= "Lease = 12 months",
    "excess_supply_ratio"        = "Excess Supply Ratio",
    "price_sensitivity"          = "Price Sensitivity (\\u03B2)",
    "timestep"                   = "Month"
  )
} else {
  price_models <- list("(1)" = m1, "(2)" = m2, "(3)" = m3)

  coef_map <- c(
    "rl_agent"          = "RL Agent (PPO)",
    "log_N"             = "log(N Landlords)",
    "rl_agent:log_N"    = "RL Agent x log(N)",
    "timestep"          = "Month"
  )
}

tbl2 <- modelsummary(
  price_models,
  coef_map = coef_map,
  stars = c("*" = 0.10, "**" = 0.05, "***" = 0.01),
  gof_omit = "AIC|BIC|Log|RMSE|Std|FE|Within",
  output = "tinytable",
  title = "Table 2: Determinants of Algorithmic Rent Pricing (Steady State)",
  notes = c(
    sprintf("Standard errors clustered at the training-seed level (%d clusters).", nr),
    "RL Agent = 1 if PPO-trained, 0 if rule-based competitive baseline.",
    "Steady state = last 120 months of 240-month evaluation episodes.",
    "Lease reference category = 1 month (month-to-month)."
  )
)

save_table(tbl2, "table2_price_regressions.rds")
save_table(price_models, "table2_models.rds")

if ("rl_agent" %in% names(coef(m4))) {
  cat(sprintf("  RL agent coefficient (col 4): %.4f (%.1f%% price premium)\n",
              coef(m4)["rl_agent"], (exp(coef(m4)["rl_agent"]) - 1) * 100))
  cat(sprintf("  SE (clustered at experiment_id): %.4f\n", se(m4)["rl_agent"]))
}
if ("log_N" %in% names(coef(m5))) {
  cat(sprintf("  log(N) coefficient (IPPO only, col 5): %.4f\n", coef(m5)["log_N"]))
}


# ============================================================================
# Table 3: Welfare / Market Outcome Regressions
# ============================================================================
cat("\n── Table 3: Welfare Regressions (clustered at experiment_id) ──\n")

steady_pos <- steady |> filter(profit > 0)

w1 <- feols(occupancy ~ rl_agent + log_N + timestep | landlord_fe + episode_fe,
            data = steady, cluster = ~experiment_id)
w2 <- feols(vacancy_rate ~ rl_agent + log_N + timestep | landlord_fe + episode_fe,
            data = steady, cluster = ~experiment_id)
w3 <- feols(log(profit) ~ rl_agent + log_N + timestep | landlord_fe + episode_fe,
            data = steady_pos, cluster = ~experiment_id)
w4 <- feols(log(revenue) ~ rl_agent + log_N + timestep | landlord_fe + episode_fe,
            data = steady |> filter(revenue > 0), cluster = ~experiment_id)

welfare_models <- list(
  "Occupancy" = w1,
  "Vacancy Rate" = w2,
  "ln(Profit)" = w3,
  "ln(Revenue)" = w4
)

coef_map_w <- c(
  "rl_agent"  = "RL Agent (PPO)",
  "log_N"     = "log(N Landlords)",
  "timestep"  = "Month"
)

tbl3 <- modelsummary(
  welfare_models,
  coef_map = coef_map_w,
  stars = c("*" = 0.10, "**" = 0.05, "***" = 0.01),
  gof_omit = "AIC|BIC|Log|RMSE|Std|FE|Within",
  output = "tinytable",
  title = "Table 3: Effect of RL Pricing on Market Outcomes",
  notes = c(
    "All specifications include landlord and episode fixed effects.",
    sprintf("Standard errors clustered at the training-seed level (%d clusters).", nr)
  )
)

save_table(tbl3, "table3_welfare_regressions.rds")
save_table(welfare_models, "table3_models.rds")


# ============================================================================
# Table 4: Collusion Indicators by Market Size (IPPO only)
# ============================================================================
cat("\n── Table 4: Collusion Indicators by Market Size ──\n")

ippo_panel <- steady |> filter(rl_agent == 1)

# Price CV: per (N, experiment_id, episode_id, timestep) → run-level mean → across-run
cv_raw <- ippo_panel |>
  group_by(N_factor, experiment_id, episode_id, timestep) |>
  summarise(price_cv = sd(price) / mean(price), .groups = "drop")

cv_run <- cv_raw |>
  group_by(N_factor, experiment_id) |>
  summarise(run_cv = mean(price_cv, na.rm = TRUE), .groups = "drop")

cv_stats <- cv_run |>
  group_by(N_factor) |>
  summarise(
    mean_cv = mean(run_cv), se_cv = sd(run_cv) / sqrt(n()),
    .groups = "drop"
  )

# Pairwise price correlation: per run → across-run
corr_per_run <- ippo_panel |>
  group_by(N_factor, experiment_id) |>
  group_modify(~ {
    wide <- .x |>
      select(episode_id, timestep, landlord_id, price) |>
      pivot_wider(names_from = landlord_id, values_from = price, values_fn = mean)
    cor_cols <- wide |> select(where(is.numeric)) |> select(-episode_id, -timestep)
    if (ncol(cor_cols) < 2) return(tibble(run_corr = NA_real_))
    cm <- cor(cor_cols, use = "pairwise.complete.obs")
    tibble(run_corr = mean(cm[upper.tri(cm)], na.rm = TRUE))
  }) |>
  ungroup()

corr_stats <- corr_per_run |>
  group_by(N_factor) |>
  summarise(
    mean_corr = mean(run_corr, na.rm = TRUE),
    se_corr   = sd(run_corr, na.rm = TRUE) / sqrt(n()),
    .groups = "drop"
  )

# Steady-state markup: run-level → across-run
max_t <- max(ippo_panel$timestep)
ss_start <- max(0, max_t - round(max_t / 2))
markup_run <- ippo_panel |>
  filter(timestep >= ss_start) |>
  group_by(N_factor, experiment_id) |>
  summarise(run_markup = mean(lerner_index, na.rm = TRUE), .groups = "drop")

markup_ss <- markup_run |>
  group_by(N_factor) |>
  summarise(
    mean_markup = mean(run_markup), se_markup = sd(run_markup) / sqrt(n()),
    .groups = "drop"
  )

# Assemble table
collusion_display <- cv_stats |>
  rename(`N Landlords` = N_factor) |>
  left_join(corr_stats |> rename(`N Landlords` = N_factor), by = "N Landlords") |>
  left_join(markup_ss |> rename(`N Landlords` = N_factor), by = "N Landlords") |>
  transmute(
    `N Landlords`,
    `Price CV` = sprintf("%.3f (%.3f)", mean_cv, se_cv),
    `Pairwise Price Corr.` = sprintf("%.3f (%.3f)", mean_corr, se_corr),
    `Steady-State Lerner` = sprintf("%.3f (%.3f)", mean_markup, se_markup)
  )

tbl4_note <- paste(
  "Run-level means (SE across runs in parentheses). PPO agents only.",
  "Price CV = SD/mean of landlord prices per timestep.",
  "Pairwise corr. = mean Pearson r of all landlord price pairs within a run.",
  "Lerner Index = (P - MC) / P in steady state (last half of simulation)."
)

tbl4 <- paste0(
  knitr::kable(collusion_display,
               caption = "Table 4: Collusion Indicators by Market Size (PPO Agents)",
               format = "pipe"),
  "\n\n*Note:* ", tbl4_note, "\n"
)

save_table(tbl4, "table4_collusion_indicators.rds")


# ============================================================================
# Table 5: Elasticity by Income Quintile
# ============================================================================
cat("\n── Table 5: Elasticity Estimates ──\n")

if (!is.null(tenants) && "elasticity" %in% names(tenants)) {
  elast_data <- tenants |>
    filter(!is.na(elasticity), is.finite(elasticity), housed, timestep > 0)

  if (nrow(elast_data) > 0) {
    # Run-level elasticity per quintile
    elast_run <- elast_data |>
      group_by(condition_label, experiment_id, income_quintile) |>
      summarise(run_elast = mean(elasticity, na.rm = TRUE), .groups = "drop")

    elast_table <- elast_run |>
      group_by(condition_label, income_quintile) |>
      summarise(
        mean_elast = mean(run_elast, na.rm = TRUE),
        se_elast   = sd(run_elast, na.rm = TRUE) / sqrt(n()),
        .groups = "drop"
      ) |>
      mutate(
        quintile_label = paste0("Q", income_quintile),
        display = sprintf("%.3f (%.3f)", mean_elast, se_elast)
      )

    elast_wide <- elast_table |>
      select(condition_label, quintile_label, display) |>
      pivot_wider(names_from = quintile_label, values_from = display)

    tbl5 <- paste0(
      knitr::kable(elast_wide,
                   caption = "Table 5: Own-Price Elasticity of Demand by Income Quintile",
                   format = "pipe",
                   col.names = c("Agent Type", paste0("Q", 1:5))),
      "\n\n*Note:* ",
      "Run-level mean elasticity (SE across runs in parentheses). ",
      sprintf("N = %d independent training runs. ", nr),
      "Computed from the McFadden conditional logit model. ",
      "Q1 = lowest income quintile, Q5 = highest.\n"
    )

    save_table(tbl5, "table5_elasticity.rds")
  } else {
    cat("  No valid elasticity data available\n")
  }
} else {
  cat("  Tenant snapshots with elasticity not available — skipping Table 5\n")
}


message("\n03_regressions.R complete.")
