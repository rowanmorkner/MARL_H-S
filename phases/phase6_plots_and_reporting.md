# Phase 6: Comparison Plots & Reporting

## Goal
Build the visual analysis layer: Control vs Treatment comparison plots, compliance visualizations, and welfare analysis charts. These are the figures for the paper.

## Prerequisites
- Phase 4 complete (panel dataset)
- Phase 5 complete (statistical results)

---

## Tasks

### 6.1 Control vs Treatment Price Trajectory Overlay
**File:** `src/analysis/plots.py` (modify)
**Effort:** Small

**The most important visual in the paper.**

- X-axis: timestep (0-119 months)
- Y-axis: mean rent price
- Two lines: Control mean (blue) + Treatment mean (red)
- Shaded bands: ±1 SD across episodes
- Horizontal reference line: marginal cost
- Annotation: price premium percentage at steady state

Also generate per-episode version (50 thin lines per condition, with means highlighted).

---

### 6.2 Compliance Rate Over Time
**File:** `src/analysis/plots.py` (modify)
**Effort:** Small

- X-axis: timestep
- Y-axis: compliance rate (0-1)
- Mean compliance across episodes (line) + ±1 SD band
- Horizontal reference: 0.2 (random baseline = 1/5 actions match by chance)

Insight: does compliance increase over the episode? Stable? Decreasing?

---

### 6.3 Lerner Index Comparison
**File:** `src/analysis/plots.py` (modify)
**Effort:** Small

Two options:
1. **Box plot:** Control vs Treatment Lerner Index distributions (across all landlord-month observations)
2. **Time series:** Mean Lerner Index over time for both conditions

Include both — box plot for the paper, time series for appendix.

---

### 6.4 Welfare Loss Over Time
**File:** `src/analysis/plots.py` (modify)
**Effort:** Small

- X-axis: timestep
- Y-axis: consumer surplus gap (Treatment - Control)
- Shows cumulative welfare loss from hub-and-spoke mechanism
- Negative = Treatment worse for consumers (expected under H1)

---

### 6.5 Treatment Effect Distribution
**File:** `src/analysis/plots.py` (modify)
**Effort:** Small

- Histogram of per-episode price premiums
  - `premium_e = (mean_treatment_price_e - mean_control_price_e) / mean_control_price_e`
  - One observation per episode (50 bars)
- Vertical line at 0 (null hypothesis)
- Annotate with p-value from paired t-test

---

### 6.6 Defection Analysis
**File:** `src/analysis/plots.py` (modify)
**Effort:** Small

When landlords deviate from Hub recommendations:
1. **What do they choose?** Bar chart: recommended action vs actual action (confusion matrix heatmap)
2. **Is defection profitable?** Scatter plot: defection instances, x=Hub rec price, y=actual price, color=profit difference
3. **When do they defect?** Time series of defection rate — early vs late in episode

---

### 6.7 Rent Burden Comparison
**File:** `src/analysis/plots.py` (modify)
**Effort:** Small

- Side-by-side histograms or overlapping KDE: rent burden distribution for Control vs Treatment
- Vertical line at 30% (cost-burdened threshold)
- Annotate: % cost-burdened in each condition

---

### 6.8 Generate Paper-Ready Figure Set
**File:** `scripts/generate_figures.py` (new)
**Effort:** Small
**Dependencies:** #6.1–#6.7

Script that loads the panel dataset and generates all figures in publication-ready format:
- High DPI (300+)
- Consistent color scheme (blue=Control, red=Treatment)
- LaTeX-compatible labels (mathtext)
- Saves to `figures/` directory with descriptive names

Figure numbering for paper:
1. Price trajectories overlay
2. Compliance rate over time
3. Lerner Index comparison (box plot)
4. Treatment effect distribution
5. Defection analysis (confusion matrix)
6. Rent burden comparison
7. Welfare loss over time

---

## Acceptance Criteria
- [ ] All 7 plot types generate without error
- [ ] Plots are visually clear and publication-ready
- [ ] Consistent styling across all figures
- [ ] `generate_figures.py` produces complete figure set from panel data
- [ ] Figures tell a coherent story about whether H0 or H1 is supported

## Estimated Effort
~1-2 days
