Research Question Framing

  RQ: Does centralized algorithmic pricing coordination (modeling RealPage-style platforms) lead to supracompetitive rents, tacit collusion, and reduced tenant welfare compared to independent competitive
  pricing in rental housing markets?

  Sub-questions:
  - How large is the price premium from Hub coordination?
  - Does the effect vary with market concentration (N=20 vs N=50)?
  - Who bears the welfare cost — which income groups are most harmed?
  - Does the Hub produce price convergence consistent with tacit collusion?

  ---
  Tables (5–6)

  Table 1: Summary Statistics

  Panel A (Market-level): mean price, occupancy, revenue, profit, vacancy rate, HHI, markup (Lerner index), price correlation, price CV — by condition (control vs treatment). Report mean, SD, min, max, N.

  Panel B (Tenant-level): income, rent, rent burden (rent/income), % cost-burdened (>30%), % severely burdened (>50%), homelessness rate, own-price elasticity — by condition.

  This is your "here's what the data looks like" table. You already have summary_stats and the metrics module to compute all of these.

  Table 2: Main Regression — Price Effect of Hub Coordination

  DV: ln(price). Unit: landlord-month.

  ┌──────────────────┬─────┬─────┬─────┬─────┬─────┐
  │                  │ (1) │ (2) │ (3) │ (4) │ (5) │
  ├──────────────────┼─────┼─────┼─────┼─────┼─────┤
  │ Treatment        │ β₁  │ β₁  │ β₁  │ β₁  │ β₁  │
  ├──────────────────┼─────┼─────┼─────┼─────┼─────┤
  │ Time trend       │     │ X   │ X   │ X   │ X   │
  ├──────────────────┼─────┼─────┼─────┼─────┼─────┤
  │ Landlord FE      │     │     │ X   │ X   │ X   │
  ├──────────────────┼─────┼─────┼─────┼─────┼─────┤
  │ Episode FE       │     │     │     │ X   │ X   │
  ├──────────────────┼─────┼─────┼─────┼─────┼─────┤
  │ Treatment × Time │     │     │     │     │ X   │
  ├──────────────────┼─────┼─────┼─────┼─────┼─────┤
  │ N                │     │     │     │     │     │
  ├──────────────────┼─────┼─────┼─────┼─────┼─────┤
  │ R²               │     │     │     │     │     │
  └──────────────────┴─────┴─────┴─────┴─────┴─────┘

  β₁ interpretation: % increase in rent attributable to Hub coordination, holding landlord identity, time, and episode fixed. This is your headline number.

  Table 3: Welfare Impact — Rent Burden Regressions

  DV: rent burden (continuous), cost-burdened indicator (>30%), severely burdened (>50%).

  Columns by income quintile or with income-quintile interactions. Key coefficient: Treatment × Low-Income — shows whether algorithmic pricing is regressive (disproportionately harms low-income tenants).

  Table 4: Market Structure Heterogeneity

  DV: ln(price). Include Treatment × N interaction (or run separately for N=20, N=50).

  β₃ on the interaction tells you: does the Hub's ability to raise prices increase or decrease with the number of competitors? Theory predicts coordination is more valuable when N is larger (harder to
  collude without a coordinator).

  Table 5: Collusion Indicators

  Compare across conditions: price correlation matrix (avg pairwise Pearson ρ), price convergence step, price CV at steady state, HHI. Could present as a compact comparison table with t-tests or
  permutation tests for significance.

  Table 6 (optional): Elasticity Estimates

  Own-price elasticity by income quintile × condition. You already compute per-tenant elasticity in the tenant snapshots. Shows whether the Hub exploits inelastic demand segments more aggressively.

  ---
  Figures (10–12)

  Figure 1: Income Distribution

  Histogram of Sacramento ACS incomes with vertical lines at affordability thresholds (30% and 50% of income → corresponding rent levels at the initial rent). You have plot_income_distribution() already.
  This grounds the reader in the realistic heterogeneity.

  Figure 2: Price Trajectories — Control vs Treatment

  Two-panel or overlay: mean price over time ± 95% CI band. One line for control, one for treatment. Marginal cost reference line. This is the hero figure — shows the price premium visually. Use the
  experiment_panel data grouped by condition × timestep.

  Figure 3: Price Distribution (Density/Violin)

  Kernel density or violin plot of steady-state prices (e.g., last 60 months) by condition. Shows not just the mean shift but the entire distribution — does the Hub compress price dispersion
  (convergence)?

  Figure 4: Price Correlation Heatmaps

  Side-by-side heatmaps: pairwise landlord price correlations under control vs treatment. High correlation under treatment = evidence of tacit collusion / coordinated pricing. You have
  plot_price_correlation_heatmap().

  Figure 5: HHI Over Time

  Control vs treatment with DOJ/FTC thresholds (1500 = moderate, 2500 = concentrated). Shows whether Hub coordination increases effective market concentration. You have plot_hhi_over_time().

  Figure 6: Markup (Lerner Index) Over Time

  Treatment should show higher markups diverging from the competitive baseline (1.0). Already in plot_markup_over_time().

  Figure 7: Rent Burden Distribution

  Overlaid histograms or density plots of rent-to-income ratio by condition, with 30% and 50% thresholds. Shows the welfare shift. You have plot_rent_burden_distribution().

  Figure 8: Rent Burden by Income Quintile

  Grouped bar chart: mean rent burden by income quintile × condition. This is the distributional equity figure — expect low-income quintiles to be hit hardest. This one you'd need to create.

  Figure 9: Homelessness Over Time

  Control vs treatment lines. Shows whether Hub pricing pushes tenants out of the market entirely. You have plot_homeless_over_time().

  Figure 10: Consumer Surplus Over Time

  Affordability headroom comparison. You have plot_consumer_surplus().

  Figure 11: Treatment Effect by Market Size

  Faceted or grouped: price premium (treatment - control) / control for N=20 vs N=50. Could be a bar chart with CIs or a coefficient plot from Table 4 regressions.

  Figure 12: Tenant Mobility / Churn

  Moves per timestep, control vs treatment. Higher churn under treatment could indicate tenants searching more desperately for affordable options. You have plot_tenant_mobility().

  ---
  Statistical Tests & Regressions

  Regressions (use statsmodels or linearmodels for panel FE):
  1. OLS/FE panel regression on ln(price) — your main specification
  2. Probit/logit on cost-burdened indicator (binary DV)
  3. OLS on rent burden (continuous)
  4. DID-style if you frame control as pre and treatment as post (though here it's cross-sectional matched-seed, so it's more like a randomized experiment)

  Tests:
  - Welch's t-test or Mann-Whitney U for price differences between conditions (Table 5 / robustness)
  - F-test for joint significance of interaction terms
  - Clustered standard errors at the episode level (episodes are independent, landlord-months within an episode are not)

  Additional ideas:
  - Gini coefficient on rents within each condition — does Hub increase or decrease rent inequality among landlords?
  - Quantile regression on prices at 10th, 50th, 90th percentile — does the Hub raise the floor, the ceiling, or both?
  - Compliance analysis (treatment only): what's the compliance rate? Do landlords that comply more see higher/lower profits? This is two_level-specific.
  - Dynamic treatment effects: does the price premium grow over time? Plot β₁(t) from a time-interacted regression.

  ---
  Coefficient Interpretations (for your bullet points)

  For the main specification ln(price) = α + β₁·Treatment + ...:
  - β₁ (Treatment): A 1-unit change (0→1, control→treatment) is associated with a β₁ × 100% increase in rent. E.g., β₁ = 0.08 → Hub coordination raises rents by 8% on average.
  - β₂ (Time): Monthly price drift — captures organic price trends independent of treatment.
  - β₃ (Treatment × Time): Whether the treatment effect widens or narrows over time. Positive → Hub's price premium grows as it learns.
  - β₃ (Treatment × N): Whether the Hub's impact is stronger in more competitive markets (more landlords).

  ---
  File Organization Suggestion

  reports/
    morkner_rowan_quantitative.qmd    # Main document (imports results)
    analysis/
      load_data.py                     # DuckDB → DataFrames
      summary_stats.py                 # Table 1
      regressions.py                   # Tables 2–4
      figures.py                       # All figures (saves to reports/figures/)
    figures/
      fig01_income_dist.png
      fig02_price_trajectories.png
      ...

  This way you run each analysis script independently, it saves outputs (CSVs for tables, PNGs for figures), and the QMD just includes them.