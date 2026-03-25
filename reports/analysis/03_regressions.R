# ============================================================================
# 03_regressions.R — Regression tables
# ============================================================================
# All regressions cluster standard errors at the experiment_id level
# (= training seed), NOT at episode_id. Episodes within the same experiment
# share the same trained model and are not independent.
#
# Run standalone: Rscript reports/analysis/03_regressions.R
# Outputs:
#   reports/tables/table2_price_regressions.rds   (main price effect)
#   reports/tables/table3_welfare_regressions.rds  (welfare outcomes)
#   reports/tables/table4_collusion_indicators.rds (collusion evidence)
#   reports/tables/table5_elasticity.rds           (elasticity by quintile)

# Source load_data.R (works from project root, reports/, or reports/analysis/)
for (.p in c("load_data.R", "analysis/load_data.R", "reports/analysis/load_data.R")) {
  if (file.exists(.p)) { source(.p); break }
}

library(fixest)
library(modelsummary)

con <- connect_db()
panel <- load_panel(con) |> prep_panel()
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
# Table 2: Main Price Regression — Effect of Hub Coordination on Rent
# ============================================================================
cat("\n── Table 2: Price Regressions (clustered at experiment_id) ──\n")

m1 <- feols(log_price ~ treatment,
            data = panel, cluster = ~experiment_id)
m2 <- feols(log_price ~ treatment + timestep,
            data = panel, cluster = ~experiment_id)
m3 <- feols(log_price ~ treatment + timestep | landlord_fe,
            data = panel, cluster = ~experiment_id)
m4 <- feols(log_price ~ treatment + timestep | landlord_fe + episode_fe,
            data = panel, cluster = ~experiment_id)
m5 <- feols(log_price ~ treatment * timestep | landlord_fe + episode_fe,
            data = panel, cluster = ~experiment_id)

price_models <- list(
  "(1)" = m1, "(2)" = m2, "(3)" = m3, "(4)" = m4, "(5)" = m5
)

coef_map <- c(
  "treatment"          = "Hub Coordination (Treatment)",
  "timestep"           = "Month",
  "treatment:timestep" = "Hub Coordination x Month",
  "(Intercept)"        = "Intercept"
)

tbl2 <- modelsummary(
  price_models,
  coef_map = coef_map,
  stars = c("*" = 0.10, "**" = 0.05, "***" = 0.01),
  gof_omit = "AIC|BIC|Log|RMSE|Std|FE|Within",
  output = "tinytable",
  title = "Table 2: Effect of Algorithmic Pricing Coordination on Log Rent",
  notes = c(
    sprintf("Standard errors clustered at the training-seed level (%d clusters) in parentheses.", nr),
    "Treatment = 1 if landlord prices are coordinated by the Hub agent.",
    paste("Marginal cost =", MARGINAL_COST, "USD/month.")
  )
)

save_table(tbl2, "table2_price_regressions.rds")
save_table(price_models, "table2_models.rds")

cat(sprintf("  Treatment coefficient (col 4): %.4f (%.1f%% price increase)\n",
            coef(m4)["treatment"], (exp(coef(m4)["treatment"]) - 1) * 100))
cat(sprintf("  SE (clustered at experiment_id): %.4f\n", se(m4)["treatment"]))


# ============================================================================
# Table 3: Welfare / Market Outcome Regressions
# ============================================================================
cat("\n── Table 3: Welfare Regressions (clustered at experiment_id) ──\n")

panel_pos <- panel |> filter(profit > 0)

w1 <- feols(occupancy ~ treatment + timestep | landlord_fe + episode_fe,
            data = panel, cluster = ~experiment_id)
w2 <- feols(vacancy_rate ~ treatment + timestep | landlord_fe + episode_fe,
            data = panel, cluster = ~experiment_id)
w3 <- feols(log(profit) ~ treatment + timestep | landlord_fe + episode_fe,
            data = panel_pos, cluster = ~experiment_id)
w4 <- feols(log(revenue) ~ treatment + timestep | landlord_fe + episode_fe,
            data = panel |> filter(revenue > 0), cluster = ~experiment_id)

welfare_models <- list(
  "Occupancy" = w1,
  "Vacancy Rate" = w2,
  "ln(Profit)" = w3,
  "ln(Revenue)" = w4
)

coef_map_w <- c(
  "treatment" = "Hub Coordination (Treatment)",
  "timestep"  = "Month"
)

tbl3 <- modelsummary(
  welfare_models,
  coef_map = coef_map_w,
  stars = c("*" = 0.10, "**" = 0.05, "***" = 0.01),
  gof_omit = "AIC|BIC|Log|RMSE|Std|FE|Within",
  output = "tinytable",
  title = "Table 3: Effect of Hub Coordination on Market Outcomes",
  notes = c(
    "All specifications include landlord and episode fixed effects.",
    sprintf("Standard errors clustered at the training-seed level (%d clusters).", nr)
  )
)

save_table(tbl3, "table3_welfare_regressions.rds")
save_table(welfare_models, "table3_models.rds")


# ============================================================================
# Table 4: Collusion Indicators — Control vs Treatment (two-level)
# ============================================================================
cat("\n── Table 4: Collusion Indicators (two-level aggregation) ──\n")

# Price CV: per (experiment_id, episode_id, timestep) → run-level mean → across-run
cv_raw <- panel |>
  group_by(condition_label, experiment_id, episode_id, timestep) |>
  summarise(price_cv = sd(price) / mean(price), .groups = "drop")

cv_run <- cv_raw |>
  group_by(condition_label, experiment_id) |>
  summarise(run_cv = mean(price_cv, na.rm = TRUE), .groups = "drop")

cv_stats <- cv_run |>
  group_by(condition_label) |>
  summarise(
    mean_cv = mean(run_cv), se_cv = sd(run_cv) / sqrt(n()),
    .groups = "drop"
  )

# Pairwise price correlation: per run → across-run
corr_per_run <- panel |>
  group_by(condition, experiment_id) |>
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
  group_by(condition) |>
  summarise(
    mean_corr = mean(run_corr, na.rm = TRUE),
    se_corr   = sd(run_corr, na.rm = TRUE) / sqrt(n()),
    .groups = "drop"
  )

# Convergence step: per (experiment_id, episode_id) → run mean → across-run
convergence_raw <- panel |>
  group_by(condition_label, experiment_id, episode_id, timestep) |>
  summarise(cv = sd(price) / mean(price), .groups = "drop") |>
  filter(cv < 0.05) |>
  group_by(condition_label, experiment_id, episode_id) |>
  summarise(convergence_step = min(timestep), .groups = "drop")

convergence_run <- convergence_raw |>
  group_by(condition_label, experiment_id) |>
  summarise(run_conv = mean(convergence_step), .groups = "drop")

convergence <- convergence_run |>
  group_by(condition_label) |>
  summarise(
    mean_convergence = mean(run_conv), se_convergence = sd(run_conv) / sqrt(n()),
    .groups = "drop"
  )

# Steady-state markup: run-level → across-run
max_t <- max(panel$timestep)
ss_start <- max(0, max_t - round(max_t / 2))
markup_run <- panel |>
  filter(timestep >= ss_start) |>
  group_by(condition_label, experiment_id) |>
  summarise(run_markup = mean(lerner_index, na.rm = TRUE), .groups = "drop")

markup_ss <- markup_run |>
  group_by(condition_label) |>
  summarise(
    mean_markup = mean(run_markup), se_markup = sd(run_markup) / sqrt(n()),
    .groups = "drop"
  )

# Assemble table
collusion_display <- cv_stats |>
  rename(Condition = condition_label) |>
  left_join(
    corr_stats |>
      mutate(Condition = factor(condition, levels = names(CONDITION_LABELS),
                                labels = CONDITION_LABELS)) |>
      select(-condition),
    by = "Condition"
  ) |>
  left_join(convergence |> rename(Condition = condition_label), by = "Condition") |>
  left_join(markup_ss |> rename(Condition = condition_label), by = "Condition") |>
  transmute(
    Condition,
    `Price CV` = sprintf("%.3f (%.3f)", mean_cv, se_cv),
    `Pairwise Price Corr.` = sprintf("%.3f (%.3f)", mean_corr, se_corr),
    `Convergence Step` = ifelse(
      is.na(mean_convergence), "\u2014",
      sprintf("%.1f (%.1f)", mean_convergence, se_convergence)
    ),
    `Steady-State Lerner` = sprintf("%.3f (%.3f)", mean_markup, se_markup)
  )

tbl4_note <- paste(
  "Run-level means (SE across runs in parentheses).",
  sprintf("N = %d independent training runs per condition.", nr),
  "Price CV = SD/mean of landlord prices per timestep.",
  "Pairwise corr. = mean Pearson r of all landlord price pairs within a run.",
  "Convergence step = first month where CV < 5%.",
  "Lerner Index = (P - MC) / P in steady state (last half of simulation)."
)

tbl4 <- paste0(
  knitr::kable(collusion_display,
               caption = "Table 4: Collusion Indicators by Pricing Regime",
               format = "pipe"),
  "\n\n*Note:* ", tbl4_note, "\n"
)

save_table(tbl4, "table4_collusion_indicators.rds")

if (nrow(corr_stats) == 2) {
  cat(sprintf("  Mean pairwise correlation: Control=%.3f (SE=%.3f), Treatment=%.3f (SE=%.3f)\n",
              corr_stats$mean_corr[corr_stats$condition == "control"],
              corr_stats$se_corr[corr_stats$condition == "control"],
              corr_stats$mean_corr[corr_stats$condition == "treatment"],
              corr_stats$se_corr[corr_stats$condition == "treatment"]))
}


# ============================================================================
# Table 5: Elasticity by Income Quintile (two-level)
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
                   col.names = c("Pricing Regime", paste0("Q", 1:5))),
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
