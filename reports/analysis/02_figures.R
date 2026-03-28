# ============================================================================
# 02_figures.R — All publication-quality figures
# ============================================================================
# Two-level aggregation throughout: collapse within experiment_id (training
# seed) first, then compute mean ± SE across seeds. CIs use the t-distribution
# with df = n_runs - 1 for proper coverage with small cluster counts.
#
# Run standalone: Rscript reports/analysis/02_figures.R
# Outputs: reports/figures/fig*.png

# Source load_data.R (works from project root, reports/, or reports/analysis/)
for (.p in c("load_data.R", "analysis/load_data.R", "reports/analysis/load_data.R")) {
  if (file.exists(.p)) { source(.p); break }
}

library(scales)
library(patchwork)

con <- connect_db()
panel <- load_panel(con) |> prep_panel()
tenants <- load_tenant_snapshots(con) |> prep_tenants()
tenant_hist <- tryCatch(load_tenant_history(con), error = function(e) NULL)
if (!is.null(con)) dbDisconnect(con)

nr <- n_runs(panel)
cat(sprintf("\nIndependent training runs (seeds): %d\n", nr))


# ============================================================================
# Figure 1: Income Distribution
# ============================================================================
make_fig_income <- function() {
  # Use tenant snapshots if available, otherwise tenant_history
  inc_data <- NULL
  if (!is.null(tenants)) {
    inc_data <- tenants |>
      filter(timestep == 0) |>
      distinct(tenant_id, .keep_all = TRUE) |>
      pull(income)
  } else if (!is.null(tenant_hist)) {
    inc_data <- tenant_hist$income
  }
  if (is.null(inc_data) || length(inc_data) == 0) {
    message("Skipping Figure 1: no income data available")
    return(invisible(NULL))
  }

  med_inc <- median(inc_data, na.rm = TRUE)

  p <- ggplot(data.frame(income = inc_data), aes(x = income)) +
    geom_histogram(aes(y = after_stat(density)), bins = 60,
                   fill = "#4393C3", color = "white", alpha = 0.8) +
    geom_density(linewidth = 0.8, color = "#2166AC") +
    geom_vline(xintercept = med_inc, linetype = "dashed", color = "black",
               linewidth = 0.7) +
    annotate("text", x = med_inc, y = Inf, label = paste0("Median: $",
             comma(round(med_inc))), vjust = 2, hjust = -0.1, fontface = "bold") +
    scale_x_continuous(labels = dollar_format(), limits = c(0, quantile(inc_data, 0.99))) +
    labs(
      title = "Figure 1: Tenant Income Distribution",
      subtitle = "Sacramento, CA — American Community Survey (Census PUMS)",
      x = "Annual Household Income ($)",
      y = "Density",
      caption = paste0("N = ", comma(length(inc_data)), " tenants. ",
                        "Vertical dashed line = median income.")
    ) +
    theme_pub()

  save_fig(p, "fig01_income_distribution.png")
  p
}


# ============================================================================
# Figure 2: Price Trajectories — Control vs Treatment
# ============================================================================
make_fig_price_trajectories <- function() {
  price_ts <- agg_ts(panel, price)

  p <- ggplot(price_ts, aes(x = timestep, y = mean_val,
                             color = condition, fill = condition)) +
    geom_ribbon(aes(ymin = ci_lo, ymax = ci_hi), alpha = 0.15, color = NA) +
    geom_line(linewidth = 1) +
    geom_hline(yintercept = MARGINAL_COST, linetype = "dotted",
               color = "grey40", linewidth = 0.6) +
    annotate("text", x = max(price_ts$timestep), y = MARGINAL_COST,
             label = paste0("Marginal Cost = $", MARGINAL_COST),
             vjust = -0.5, hjust = 1, color = "grey40", size = 3.5) +
    scale_color_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_y_continuous(labels = dollar_format()) +
    labs(
      title = "Figure 2: Mean Rental Price Over Time by Pricing Regime",
      subtitle = sprintf("95%% CI across %d independent training runs (seeds)", nr),
      x = "Month",
      y = "Mean Monthly Rent ($)",
      color = "Pricing Regime",
      fill = "Pricing Regime",
      caption = paste0("Two-level aggregation: mean within run, then mean ± SE across runs. ",
                        "Marginal cost = $", MARGINAL_COST, "/month.")
    ) +
    theme_pub()

  save_fig(p, "fig02_price_trajectories.png")
  p
}


# ============================================================================
# Figure 3: Price Distribution (Steady-State)
# ============================================================================
make_fig_price_density <- function() {
  max_t <- max(panel$timestep)
  steady_state_start <- max(0, max_t - round(max_t / 2))

  # Collapse to run-level steady-state means for density
  ss_run_means <- panel |>
    filter(timestep >= steady_state_start) |>
    group_by(condition, experiment_id) |>
    summarise(mean_price = mean(price), .groups = "drop")

  means <- ss_run_means |>
    group_by(condition) |>
    summarise(grand_mean = mean(mean_price), .groups = "drop")

  p <- ggplot(ss_run_means, aes(x = mean_price, fill = condition,
                                 color = condition)) +
    geom_density(alpha = 0.3, linewidth = 0.8) +
    geom_vline(data = means, aes(xintercept = grand_mean, color = condition),
               linetype = "dashed", linewidth = 0.7) +
    geom_vline(xintercept = MARGINAL_COST, linetype = "dotted",
               color = "grey40", linewidth = 0.6) +
    scale_color_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_x_continuous(labels = dollar_format()) +
    labs(
      title = "Figure 3: Steady-State Price Distribution by Pricing Regime",
      subtitle = paste0("Run-level mean prices, months ", steady_state_start, "–", max_t,
                         ". Dashed lines = grand means."),
      x = "Mean Monthly Rent ($)",
      y = "Density",
      fill = "Pricing Regime",
      color = "Pricing Regime",
      caption = paste0("Each observation = one run's mean price in steady state. ",
                        "N = ", nr, " runs per condition. ",
                        "Dotted line = marginal cost ($", MARGINAL_COST, ").")
    ) +
    theme_pub()

  save_fig(p, "fig03_price_density.png")
  p
}


# ============================================================================
# Figure 4: Price Correlation Heatmaps (Control vs Treatment)
# ============================================================================
make_fig_price_correlation <- function() {
  make_cor_panel <- function(cond, label) {
    sub <- panel |>
      filter(condition == cond) |>
      select(experiment_id, episode_id, timestep, landlord_id, price) |>
      pivot_wider(names_from = landlord_id, values_from = price,
                  names_prefix = "Landlord ", values_fn = mean)

    cor_cols <- sub |> select(starts_with("Landlord"))
    if (ncol(cor_cols) < 2) return(NULL)

    cor_mat <- cor(cor_cols, use = "pairwise.complete.obs")

    cor_df <- as.data.frame(as.table(cor_mat)) |>
      setNames(c("Landlord_A", "Landlord_B", "Correlation"))

    ggplot(cor_df, aes(x = Landlord_A, y = Landlord_B, fill = Correlation)) +
      geom_tile() +
      scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                           midpoint = 0, limits = c(-1, 1)) +
      labs(title = label, x = NULL, y = NULL) +
      theme_pub(base_size = 10) +
      theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 7),
            axis.text.y = element_text(size = 7))
  }

  p1 <- make_cor_panel("control", "Independent Pricing (Control)")
  p2 <- make_cor_panel("treatment", "Hub-Coordinated Pricing (Treatment)")

  if (is.null(p1) || is.null(p2)) {
    message("Skipping Figure 4: insufficient data for correlation heatmap")
    return(invisible(NULL))
  }

  p <- p1 + p2 +
    plot_annotation(
      title = "Figure 4: Pairwise Landlord Price Correlation by Pricing Regime",
      subtitle = "Higher correlation in treatment suggests coordinated pricing behavior",
      caption = "Pearson correlation of monthly price series between all landlord pairs.",
      theme = theme_pub()
    )

  save_fig(p, "fig04_price_correlation_heatmap.png", width = 14, height = 6)
  p
}


# ============================================================================
# Figure 5: HHI Over Time
# ============================================================================
make_fig_hhi <- function() {
  # Compute HHI per (condition, experiment_id, episode_id, timestep),
  # then use two-level aggregation
  hhi_raw <- panel |>
    group_by(condition, experiment_id, episode_id, timestep) |>
    mutate(
      total_rev    = sum(revenue, na.rm = TRUE),
      market_share = ifelse(total_rev > 0, revenue / total_rev * 100, 0)
    ) |>
    summarise(hhi = sum(market_share^2, na.rm = TRUE), .groups = "drop")

  # Step 1: run-level mean HHI per timestep
  run_hhi <- hhi_raw |>
    group_by(condition, experiment_id, timestep) |>
    summarise(run_mean = mean(hhi), .groups = "drop")

  # Step 2: across-run statistics
  hhi_ts <- run_hhi |>
    group_by(condition, timestep) |>
    summarise(
      mean_hhi = mean(run_mean),
      se_hhi   = sd(run_mean) / sqrt(n()),
      n_r      = n(),
      .groups  = "drop"
    ) |>
    mutate(
      ci_lo = mean_hhi - qt(0.975, pmax(n_r - 1, 1)) * se_hhi,
      ci_hi = mean_hhi + qt(0.975, pmax(n_r - 1, 1)) * se_hhi
    )

  p <- ggplot(hhi_ts, aes(x = timestep, y = mean_hhi, color = condition)) +
    geom_line(linewidth = 0.9) +
    geom_ribbon(aes(ymin = ci_lo, ymax = ci_hi, fill = condition),
                alpha = 0.1, color = NA) +
    geom_hline(yintercept = 2500, linetype = "dashed", color = "red", alpha = 0.5) +
    geom_hline(yintercept = 1500, linetype = "dashed", color = "orange", alpha = 0.5) +
    annotate("text", x = 0, y = 2500, label = "Highly Concentrated (DOJ)",
             vjust = -0.5, hjust = 0, color = "red", size = 3) +
    annotate("text", x = 0, y = 1500, label = "Moderately Concentrated (DOJ)",
             vjust = -0.5, hjust = 0, color = "orange", size = 3) +
    scale_color_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_y_continuous(labels = comma_format()) +
    labs(
      title = "Figure 5: Market Concentration (HHI) Over Time",
      subtitle = sprintf("95%% CI across %d independent training runs", nr),
      x = "Month",
      y = "HHI",
      color = "Pricing Regime",
      fill = "Pricing Regime",
      caption = paste0("DOJ/FTC thresholds: >1,500 moderate, >2,500 highly concentrated. ",
                        "HHI computed from revenue shares per timestep.")
    ) +
    theme_pub()

  save_fig(p, "fig05_hhi_over_time.png")
  p
}


# ============================================================================
# Figure 6: Markup (Lerner Index) Over Time
# ============================================================================
make_fig_markup <- function() {
  markup_ts <- agg_ts(panel, lerner_index)

  p <- ggplot(markup_ts, aes(x = timestep, y = mean_val, color = condition)) +
    geom_line(linewidth = 0.9) +
    geom_ribbon(aes(ymin = ci_lo, ymax = ci_hi, fill = condition),
                alpha = 0.1, color = NA) +
    geom_hline(yintercept = 0, linetype = "dotted", color = "grey40") +
    scale_color_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_y_continuous(labels = percent_format()) +
    labs(
      title = "Figure 6: Market Power (Lerner Index) Over Time",
      subtitle = sprintf("95%% CI across %d independent training runs", nr),
      x = "Month",
      y = "Lerner Index",
      color = "Pricing Regime",
      fill = "Pricing Regime",
      caption = paste0("Marginal cost = $", MARGINAL_COST,
                        "/month. Higher values indicate greater market power.")
    ) +
    theme_pub()

  save_fig(p, "fig06_markup_over_time.png")
  p
}


# ============================================================================
# Figure 7: Rent Burden Distribution (requires tenant snapshots)
# ============================================================================
make_fig_rent_burden <- function() {
  if (is.null(tenants)) {
    message("Skipping Figure 7: no tenant snapshot data")
    return(invisible(NULL))
  }

  burden_data <- tenants |>
    filter(housed, timestep > 0, !is.na(rent_burden), is.finite(rent_burden),
           rent_burden > 0, rent_burden < 2)

  p <- ggplot(burden_data, aes(x = rent_burden, fill = condition,
                                color = condition)) +
    geom_density(alpha = 0.3, linewidth = 0.8) +
    geom_vline(xintercept = AFFORDABILITY_SOFT, linetype = "dashed",
               color = "orange", linewidth = 0.7) +
    geom_vline(xintercept = AFFORDABILITY_HARD, linetype = "dashed",
               color = "red", linewidth = 0.7) +
    annotate("text", x = AFFORDABILITY_SOFT, y = Inf,
             label = paste0(AFFORDABILITY_SOFT * 100, "% Threshold"),
             vjust = 2, hjust = -0.1, color = "orange", size = 3.5) +
    annotate("text", x = AFFORDABILITY_HARD, y = Inf,
             label = paste0(AFFORDABILITY_HARD * 100, "% Threshold"),
             vjust = 2, hjust = -0.1, color = "red", size = 3.5) +
    scale_color_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_x_continuous(labels = percent_format()) +
    labs(
      title = "Figure 7: Rent Burden Distribution by Pricing Regime",
      subtitle = "Rent-to-income ratio for housed tenants",
      x = "Rent Burden (Annual Rent / Annual Income)",
      y = "Density",
      fill = "Pricing Regime",
      color = "Pricing Regime",
      caption = paste0("Orange: ", AFFORDABILITY_SOFT * 100,
                        "% cost-burdened threshold. Red: ", AFFORDABILITY_HARD * 100,
                        "% severe burden ceiling. Excludes unhoused tenants and initial period.")
    ) +
    theme_pub()

  save_fig(p, "fig07_rent_burden_distribution.png")
  p
}


# ============================================================================
# Figure 8: Rent Burden by Income Quintile (two-level aggregation)
# ============================================================================
make_fig_burden_quintile <- function() {
  if (is.null(tenants)) {
    message("Skipping Figure 8: no tenant snapshot data")
    return(invisible(NULL))
  }

  # Step 1: run-level means per quintile
  run_burden <- tenants |>
    filter(housed, timestep > 0, !is.na(rent_burden), is.finite(rent_burden)) |>
    group_by(condition, experiment_id, income_quintile) |>
    summarise(
      run_mean_burden  = mean(rent_burden, na.rm = TRUE),
      .groups = "drop"
    )

  # Step 2: across-run statistics
  burden_by_q <- run_burden |>
    group_by(condition, income_quintile) |>
    summarise(
      mean_burden = mean(run_mean_burden, na.rm = TRUE),
      se_burden   = sd(run_mean_burden, na.rm = TRUE) / sqrt(n()),
      n_r         = n(),
      .groups = "drop"
    ) |>
    mutate(
      quintile_label = factor(income_quintile,
                              labels = c("Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"))
    )

  p <- ggplot(burden_by_q, aes(x = quintile_label, y = mean_burden,
                                fill = condition)) +
    geom_col(position = position_dodge(0.8), width = 0.7, alpha = 0.85) +
    geom_errorbar(aes(ymin = mean_burden - qt(0.975, pmax(n_r - 1, 1)) * se_burden,
                      ymax = mean_burden + qt(0.975, pmax(n_r - 1, 1)) * se_burden),
                  position = position_dodge(0.8), width = 0.2) +
    geom_hline(yintercept = AFFORDABILITY_SOFT, linetype = "dashed",
               color = "orange", linewidth = 0.6) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_y_continuous(labels = percent_format()) +
    labs(
      title = "Figure 8: Mean Rent Burden by Income Quintile and Pricing Regime",
      subtitle = sprintf("Error bars = 95%% CI across %d training runs. Dashed = 30%% threshold.", nr),
      x = "Income Quintile",
      y = "Mean Rent Burden (Rent / Income)",
      fill = "Pricing Regime"
    ) +
    theme_pub()

  save_fig(p, "fig08_burden_by_quintile.png")
  p
}


# ============================================================================
# Figure 9: Vacancy Rate Over Time
# ============================================================================
make_fig_vacancy <- function() {
  vac_ts <- agg_ts(panel, vacancy_rate)

  p <- ggplot(vac_ts, aes(x = timestep, y = mean_val, color = condition)) +
    geom_line(linewidth = 0.9) +
    geom_ribbon(aes(ymin = ci_lo, ymax = ci_hi, fill = condition),
                alpha = 0.1, color = NA) +
    scale_color_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_y_continuous(labels = percent_format()) +
    labs(
      title = "Figure 9: Market Vacancy Rate Over Time",
      subtitle = sprintf("95%% CI across %d independent training runs", nr),
      x = "Month",
      y = "Vacancy Rate",
      color = "Pricing Regime",
      fill = "Pricing Regime",
      caption = "Vacancy rate = fraction of total units unoccupied."
    ) +
    theme_pub()

  save_fig(p, "fig09_vacancy_over_time.png")
  p
}


# ============================================================================
# Figure 10: Tenant Mobility (Churn) Over Time
# ============================================================================
make_fig_mobility <- function() {
  # Total moves per (condition, experiment_id, episode_id, timestep)
  moves_raw <- panel |>
    group_by(condition, experiment_id, episode_id, timestep) |>
    summarise(total_moves = sum(moves, na.rm = TRUE), .groups = "drop")

  # Step 1: run-level mean per timestep
  run_moves <- moves_raw |>
    group_by(condition, experiment_id, timestep) |>
    summarise(run_mean = mean(total_moves), .groups = "drop")

  # Step 2: across-run statistics
  moves_ts <- run_moves |>
    group_by(condition, timestep) |>
    summarise(
      mean_moves = mean(run_mean),
      se_moves   = sd(run_mean) / sqrt(n()),
      n_r        = n(),
      .groups = "drop"
    ) |>
    mutate(
      ci_lo = mean_moves - qt(0.975, pmax(n_r - 1, 1)) * se_moves,
      ci_hi = mean_moves + qt(0.975, pmax(n_r - 1, 1)) * se_moves
    )

  p <- ggplot(moves_ts, aes(x = timestep, y = mean_moves, color = condition)) +
    geom_line(linewidth = 0.9) +
    geom_ribbon(aes(ymin = ci_lo, ymax = ci_hi, fill = condition),
                alpha = 0.1, color = NA) +
    scale_color_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    scale_fill_manual(values = COLOR_PALETTE, labels = CONDITION_LABELS) +
    labs(
      title = "Figure 10: Tenant Mobility (Moves per Month)",
      subtitle = sprintf("95%% CI across %d independent training runs", nr),
      x = "Month",
      y = "Number of Tenant Moves",
      color = "Pricing Regime",
      fill = "Pricing Regime"
    ) +
    theme_pub()

  save_fig(p, "fig10_tenant_mobility.png")
  p
}


# ============================================================================
# Figure 11: Hub Compliance Over Time (Treatment Only)
# ============================================================================
make_fig_compliance <- function() {
  hub_data <- panel |>
    filter(condition == "treatment", !is.na(complied))

  if (nrow(hub_data) == 0) {
    message("Skipping Figure 11: no hub compliance data")
    return(invisible(NULL))
  }

  # Two-level: run-level compliance per timestep
  run_comp <- hub_data |>
    group_by(experiment_id, timestep) |>
    summarise(
      run_compliance  = mean(complied, na.rm = TRUE),
      run_hub_reward  = mean(hub_reward, na.rm = TRUE),
      .groups = "drop"
    )

  comp_ts <- run_comp |>
    group_by(timestep) |>
    summarise(
      mean_compliance = mean(run_compliance),
      se_compliance   = sd(run_compliance) / sqrt(n()),
      mean_hub_reward = mean(run_hub_reward),
      se_hub_reward   = sd(run_hub_reward) / sqrt(n()),
      n_r             = n(),
      .groups = "drop"
    )

  t_crit <- qt(0.975, max(comp_ts$n_r[1] - 1, 1))

  p1 <- ggplot(comp_ts, aes(x = timestep, y = mean_compliance)) +
    geom_line(color = COLOR_TREATMENT, linewidth = 0.9) +
    geom_ribbon(aes(ymin = mean_compliance - t_crit * se_compliance,
                    ymax = mean_compliance + t_crit * se_compliance),
                fill = COLOR_TREATMENT, alpha = 0.15) +
    scale_y_continuous(labels = percent_format(), limits = c(0, 1)) +
    labs(title = "Landlord Compliance with Hub Recommendations",
         x = "Month", y = "Compliance Rate") +
    theme_pub()

  p2 <- ggplot(comp_ts, aes(x = timestep, y = mean_hub_reward)) +
    geom_line(color = COLOR_TREATMENT, linewidth = 0.9) +
    geom_ribbon(aes(ymin = mean_hub_reward - t_crit * se_hub_reward,
                    ymax = mean_hub_reward + t_crit * se_hub_reward),
                fill = COLOR_TREATMENT, alpha = 0.15) +
    labs(title = "Hub Agent Reward Over Time",
         x = "Month", y = "Mean Hub Reward") +
    theme_pub()

  p <- p1 / p2 +
    plot_annotation(
      title = "Figure 11: Hub Coordination Dynamics (Treatment Only)",
      subtitle = sprintf("95%% CI across %d independent training runs", nr),
      caption = "Top: fraction of landlords exactly matching hub recommendation. Bottom: hub reward signal.",
      theme = theme_pub()
    )

  save_fig(p, "fig11_hub_compliance.png", height = 9)
  p
}


# ============================================================================
# Figure 12: Price Premium Over Time (Treatment Effect Dynamics)
# ============================================================================
make_fig_price_premium <- function() {
  if (length(unique(panel$condition)) < 2) {
    message("Skipping Figure 12: need both conditions")
    return(invisible(NULL))
  }

  # Step 1: episode-level mean price per condition
  episode_prices <- panel |>
    group_by(condition, experiment_id, episode_id, timestep) |>
    summarise(mean_price = mean(price), .groups = "drop") |>
    pivot_wider(names_from = condition, values_from = mean_price) |>
    mutate(premium_pct = (treatment - control) / control * 100)

  # Step 2: run-level mean premium
  run_premium <- episode_prices |>
    group_by(experiment_id, timestep) |>
    summarise(run_premium = mean(premium_pct, na.rm = TRUE), .groups = "drop")

  # Step 3: across-run statistics
  premium <- run_premium |>
    group_by(timestep) |>
    summarise(
      mean_premium = mean(run_premium, na.rm = TRUE),
      se_premium   = sd(run_premium, na.rm = TRUE) / sqrt(n()),
      n_r          = n(),
      .groups = "drop"
    ) |>
    mutate(
      ci_lo = mean_premium - qt(0.975, pmax(n_r - 1, 1)) * se_premium,
      ci_hi = mean_premium + qt(0.975, pmax(n_r - 1, 1)) * se_premium
    )

  p <- ggplot(premium, aes(x = timestep, y = mean_premium)) +
    geom_ribbon(aes(ymin = ci_lo, ymax = ci_hi),
                fill = COLOR_TREATMENT, alpha = 0.15) +
    geom_line(color = COLOR_TREATMENT, linewidth = 1) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "grey40") +
    scale_y_continuous(labels = function(x) paste0(round(x, 1), "%")) +
    labs(
      title = "Figure 12: Hub Price Premium Over Time",
      subtitle = sprintf("95%% CI across %d independent training runs (seeds)", nr),
      x = "Month",
      y = "Price Premium (%)",
      caption = paste0("Premium = (Treatment - Control) / Control x 100. ",
                        "Positive values = Hub raises prices above competitive levels.")
    ) +
    theme_pub()

  save_fig(p, "fig12_price_premium.png")
  p
}


# ============================================================================
# Generate all figures
# ============================================================================
cat("\n══════════════════════════════════════════════════\n")
cat("  Generating all figures...\n")
cat("══════════════════════════════════════════════════\n\n")

make_fig_income()
make_fig_price_trajectories()
make_fig_price_density()
make_fig_price_correlation()
make_fig_hhi()
make_fig_markup()
make_fig_rent_burden()
make_fig_burden_quintile()
make_fig_vacancy()
make_fig_mobility()
make_fig_compliance()
make_fig_price_premium()

message("\n02_figures.R complete. All figures saved to: ", FIG_DIR)
