# Phase 5: Statistical Analysis & Hypothesis Testing

## Goal
Implement formal statistical analysis: Fixed Effects panel regression, hypothesis testing, and metrics that directly address the research question. This produces the core results for the paper.

## Prerequisites
- Phase 4 complete (panel dataset from 50 paired episodes)

---

## Tasks

### 5.1 Implement Panel Regression Analysis
**File:** `scripts/statistical_analysis.py`
**Effort:** Medium
**Dependencies:** Phase 4

**Primary regression (Fixed Effects):**
```
Price_it = β₀ + β₁·HubAlgorithm_t + γ·X_it + α_i + ε_it
```

Where:
- `Price_it`: rent price for landlord i at time t
- `HubAlgorithm_t`: binary indicator (1=Treatment, 0=Control)
- `X_it`: control variables (occupancy, market_vacancy, expiry_risk)
- `α_i`: landlord fixed effects
- `ε_it`: error term

**β₁ is the coefficient of interest:** a statistically significant positive β₁ = evidence of algorithmic collusion.

**Implementation using `linearmodels`:**
```python
from linearmodels.panel import PanelOLS

# Set panel index
panel = df.set_index(["landlord_episode_id", "timestep"])

# landlord_episode_id = f"{episode_id}_{landlord_id}_{condition}"
# This uniquely identifies a landlord trajectory

model = PanelOLS(
    dependent=panel["price"],
    exog=panel[["hub_algorithm", "occupancy", "market_vacancy", "expiry_risk"]],
    entity_effects=True,
)
result = model.fit(cov_type="clustered", cluster_entity=True)
```

**Robustness specifications:**
1. **Base model:** Entity FE only
2. **Time FE:** Add timestep fixed effects
3. **Two-way FE:** Entity + time FE
4. **Clustered SE:** Cluster at episode level (captures within-episode correlation)
5. **Bootstrapped CI:** 1000 bootstrap resamples of episodes

---

### 5.2 Implement New Metrics
**File:** `src/analysis/metrics.py` (modify)
**Effort:** Small
**Dependencies:** Phase 4

Add the following metrics:

**Lerner Index:**
```python
def compute_lerner_index(prices: np.ndarray, marginal_cost: float) -> np.ndarray:
    """L = (P - MC) / P. Range: 0 (competitive) to approaching 1 (monopoly)."""
    return (prices - marginal_cost) / prices
```

**Compliance rate:**
```python
def compute_compliance_rate(panel_df: pd.DataFrame) -> float:
    """Fraction of treatment (landlord, timestep) pairs where landlord followed Hub."""
    treatment = panel_df[panel_df["condition"] == "treatment"]
    return treatment["complied"].mean()
```

**Compliance-conditioned price analysis:**
```python
def compliance_price_analysis(panel_df: pd.DataFrame) -> dict:
    """Compare prices when landlords comply vs defect."""
    treatment = panel_df[panel_df["condition"] == "treatment"]
    return {
        "mean_price_comply": treatment[treatment["complied"]]["price"].mean(),
        "mean_price_defect": treatment[~treatment["complied"]]["price"].mean(),
    }
```

**Price premium:**
```python
def compute_price_premium(panel_df: pd.DataFrame) -> float:
    """(mean_treatment_price - mean_control_price) / mean_control_price"""
    control_mean = panel_df[panel_df["condition"] == "control"]["price"].mean()
    treatment_mean = panel_df[panel_df["condition"] == "treatment"]["price"].mean()
    return (treatment_mean - control_mean) / control_mean
```

**Welfare loss:**
```python
def compute_welfare_loss(panel_df: pd.DataFrame) -> dict:
    """Consumer surplus difference between Control and Treatment."""
    ...
```

**Defection profit analysis:**
```python
def compute_defection_profit(panel_df: pd.DataFrame) -> dict:
    """Was defecting more profitable than following in each instance?"""
    ...
```

---

### 5.3 Implement Statistical Tests
**File:** `src/analysis/statistical.py` (new)
**Effort:** Medium
**Dependencies:** Phase 4

**Paired t-test on episode-level means:**
```python
def paired_ttest_price(panel_df: pd.DataFrame) -> dict:
    """
    Per-episode mean prices, paired test: Treatment vs Control.
    Returns t-statistic, p-value, 95% CI.
    """
    episode_means = panel_df.groupby(["episode_id", "condition"])["price"].mean().unstack()
    diff = episode_means["treatment"] - episode_means["control"]
    t_stat, p_value = scipy.stats.ttest_1samp(diff, 0)
    ci = scipy.stats.t.interval(0.95, len(diff)-1, loc=diff.mean(), scale=diff.sem())
    return {"t_stat": t_stat, "p_value": p_value, "ci_lower": ci[0], "ci_upper": ci[1]}
```

**Kolmogorov-Smirnov test on price distributions:**
```python
def ks_test_prices(panel_df: pd.DataFrame) -> dict:
    """KS test: are Treatment and Control price distributions different?"""
    ...
```

**Mann-Whitney U test (non-parametric):**
```python
def mann_whitney_prices(panel_df: pd.DataFrame) -> dict:
    """Non-parametric test for price differences."""
    ...
```

---

### 5.4 Results Export
**File:** `scripts/statistical_analysis.py`
**Effort:** Small
**Dependencies:** #5.1, #5.2, #5.3

Output formats:
1. **Console summary:** Key statistics printed to stdout
2. **LaTeX regression table:** For paper inclusion (using `stargazer` or manual formatting)
3. **JSON results:** Machine-readable for downstream analysis
4. **Summary markdown:** Human-readable results document

**Example output:**
```
=== EXPERIMENTAL RESULTS ===

Panel Size: 60,000 landlord-month observations (30,000 per condition)
Episodes: 50 paired episodes × 120 months × 5 landlords

--- Price Analysis ---
Control mean price:  $1,247.32
Treatment mean price: $1,389.45
Price premium: +11.4%

--- Regression Results ---
β₁ (HubAlgorithm): 142.13 (SE: 23.45)
p-value: 0.0001 ***
95% CI: [95.23, 189.03]
R² (within): 0.34

--- Compliance ---
Overall compliance rate: 67.3%
Compliant mean price: $1,412.89
Defecting mean price: $1,298.12

--- Market Power ---
Control Lerner Index: 0.52
Treatment Lerner Index: 0.61

--- Welfare ---
Control mean rent burden: 28.4%
Treatment mean rent burden: 31.7%
Welfare loss: -$XX per tenant per month
```

---

### 5.5 Sensitivity of Results
**Effort:** Small
**Dependencies:** #5.1

Test robustness of the main result (β₁) to:
1. Excluding first 24 months (warm-up period)
2. Excluding last 12 months (potential end-game effects)
3. Using median instead of mean prices
4. Different clustering (by episode vs by landlord vs two-way)
5. Adding interaction terms (HubAlgorithm × occupancy, HubAlgorithm × time)

---

## Acceptance Criteria
- [ ] Fixed Effects regression runs and produces β₁ estimate
- [ ] p-value and confidence intervals computed correctly
- [ ] At least 3 robustness specifications produce consistent results
- [ ] Lerner Index, compliance rate, and price premium computed
- [ ] LaTeX table generated for paper
- [ ] Results document summarizes all findings
- [ ] Statistical tests are two-sided (not cherry-picked direction)

## Estimated Effort
~2-3 days implementation + analysis

## Dependencies to Install
```
linearmodels>=6.0
scipy>=1.10
stargazer>=0.0.7  # optional, for LaTeX tables
```
