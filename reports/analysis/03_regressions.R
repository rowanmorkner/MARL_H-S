# ============================================================================
# 03_regressions.R — Regression tables for IPPO collusion study
# ============================================================================
# All regressions cluster standard errors at the experiment_id level
# (= training seed + parameter config). Each experiment is one independent
# training run producing one set of learned weights.
#
# Key variables:
#   rl_agent       = 1 if PPO-trained agents, 0 if OccupancyRuleAgent baseline
#   log_N          = log(num_landlords), captures market concentration
#   marginal_cost, moving_cost, lease_term_months, excess_supply_ratio,
#   price_sensitivity = swept economic parameters from run_configs
#
# Run standalone: Rscript reports/analysis/03_regressions.R

for (.p in c("load_data.R", "analysis/load_data.R", "reports/analysis/load_data.R")) {
  if (file.exists(.p)) { source(.p); break }
}

library(fixest)
library(modelsummary)

con <- connect_db()
steady <- load_steady_panel(con) |> prep_panel()
if (!is.null(con)) dbDisconnect(con)

nr <- n_runs(steady)
cat(sprintf("\nSteady-state panel: %s rows, %d independent runs\n",
            format(nrow(steady), big.mark = ","), nr))

# Ensure factor types for FE
steady <- steady |>
  mutate(
    landlord_fe = factor(landlord_id),
    episode_fe  = factor(paste(experiment_id, episode_id, sep = "_"))
  )

has_configs <- "marginal_cost" %in% names(steady)
cat(sprintf("Swept config params available: %s\n", has_configs))


# ============================================================================
# Table 2: Price Regressions — Market Structure and Economic Parameters
# ============================================================================
cat("\n── Table 2: Price Regressions (clustered at experiment_id) ──\n")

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
    "price_sensitivity"          = "Price Sensitivity",
    "timestep"                   = "Month"
  )
} else {
  price_models <- list("(1)" = m1, "(2)" = m2, "(3)" = m3)
  coef_map <- c(
    "rl_agent"       = "RL Agent (PPO)",
    "log_N"          = "log(N Landlords)",
    "rl_agent:log_N" = "RL Agent x log(N)",
    "timestep"       = "Month"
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
    sprintf("Standard errors clustered at the experiment level (%d clusters).", nr),
    "RL Agent = 1 if PPO-trained, 0 if rule-based competitive baseline.",
    "Steady state = last 120 months of 240-month evaluation.",
    "Lease reference category = 1 month (month-to-month)."
  )
)

save_table(tbl2, "table2_price_regressions.rds")
save_table(price_models, "table2_models.rds")

if ("rl_agent" %in% names(coef(m3))) {
  cat(sprintf("  RL agent coefficient (col 3): %.4f (%.1f%% price premium)\n",
              coef(m3)["rl_agent"], (exp(coef(m3)["rl_agent"]) - 1) * 100))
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
  "Occupancy" = w1, "Vacancy Rate" = w2, "ln(Profit)" = w3, "ln(Revenue)" = w4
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
  title = "Table 3: Effect of RL Pricing on Market Outcomes (Steady State)",
  notes = c(
    "All specifications include landlord and episode fixed effects.",
    sprintf("Standard errors clustered at the experiment level (%d clusters).", nr)
  )
)

save_table(tbl3, "table3_welfare_regressions.rds")
save_table(welfare_models, "table3_models.rds")


# ============================================================================
# Table 4: Collusion Indicators by Market Size (IPPO only, steady state)
# ============================================================================
cat("\n── Table 4: Collusion Indicators by Market Size ──\n")

ippo_panel <- steady |> filter(rl_agent == 1)

# Price CV: per (N, experiment_id, episode_id, timestep)
cv_raw <- ippo_panel |>
  group_by(N_factor, experiment_id, episode_id, timestep) |>
  summarise(price_cv = sd(price) / mean(price), .groups = "drop")

cv_run <- cv_raw |>
  group_by(N_factor, experiment_id) |>
  summarise(run_cv = mean(price_cv, na.rm = TRUE), .groups = "drop")

cv_stats <- cv_run |>
  group_by(N_factor) |>
  summarise(mean_cv = mean(run_cv), se_cv = sd(run_cv) / sqrt(n()), .groups = "drop")

# Pairwise price correlation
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
  summarise(mean_corr = mean(run_corr, na.rm = TRUE),
            se_corr = sd(run_corr, na.rm = TRUE) / sqrt(n()), .groups = "drop")

# Steady-state markup
markup_run <- ippo_panel |>
  group_by(N_factor, experiment_id) |>
  summarise(run_markup = mean(lerner_index, na.rm = TRUE), .groups = "drop")

markup_ss <- markup_run |>
  group_by(N_factor) |>
  summarise(mean_markup = mean(run_markup), se_markup = sd(run_markup) / sqrt(n()),
            .groups = "drop")

# Assemble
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

tbl4 <- paste0(
  knitr::kable(collusion_display,
               caption = "Table 4: Collusion Indicators by Market Size (PPO Agents, Steady State)",
               format = "pipe"),
  "\n\n*Note:* Run-level means (SE across runs). ",
  "Price CV = SD/mean of landlord prices per timestep. ",
  "Pairwise corr. = mean Pearson r of all landlord price pairs. ",
  "Lerner Index = (P - MC) / P.\n"
)

save_table(tbl4, "table4_collusion_indicators.rds")

message("\n03_regressions.R complete.")
