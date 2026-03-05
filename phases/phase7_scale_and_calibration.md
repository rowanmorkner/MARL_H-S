# Phase 7: Scale-Up & Real Data Calibration

## Goal
Strengthen external validity: scale from 1,000 to 10,000 tenants (as specified in the proposal), calibrate income distributions from Census PUMS data, and benchmark rents against Zillow ZORI.

## Prerequisites
- Phases 1-6 complete (core experiment working at 1k scale)

---

## Tasks

### 7.1 Scale to 10,000 Tenants
**Effort:** Medium
**Dependencies:** None (can be done in parallel with other P1 tasks)

The `PhysicsEngine` is already vectorized NumPy, so this should work without architectural changes. However, scaling 10x requires validation.

**Performance profiling:**
```bash
uv run python scripts/benchmark.py --num-tenants 10000 --num-steps 120
```

**Expected issues & mitigations:**
| Issue | Mitigation |
|-------|-----------|
| Memory: tenant matrix = 10k × 6 × float32 = 240KB (trivial) | No issue |
| Logit computation: utility matrix = 10k × 5 (shoppers × landlords) | Still vectorized, should be fast |
| Data export: 10k × 120 = 1.2M rows per episode × 50 = 60M rows | Aggregate to landlord-level for regression, write tenant snapshots selectively |
| DuckDB ingestion speed at 60M rows | Use batch inserts, consider Parquet for raw data |

**Actions:**
1. Run benchmark at 10k tenants, verify <1 second/step
2. If slow, profile and optimize the bottleneck (likely logit matrix computation)
3. Update `collect_data.py` to aggregate tenant data at export time (don't write 60M row CSVs)
4. Add `--tenant-snapshot-interval` flag (e.g., every 12 steps) for selective tenant snapshots
5. Consider Parquet format for large-scale data

**Config change:**
```python
# Update default or document recommended flag
--num-tenants 10000
```

---

### 7.2 Census PUMS Income Calibration
**Effort:** Medium
**Dependencies:** None

Replace the synthetic log-normal income distribution with empirical moments from U.S. Census PUMS data.

**Steps:**
1. Download 2023/2024 ACS PUMS person-level file from Census Bureau
   - Filter: renter households (TEN == 3), income > 0
   - Variables: HINCP (household income), TEN (tenure), ADJINC (income adjustment factor)
2. Compute empirical moments:
   - Mean, median, std of renter household income
   - Fit log-normal parameters (mu, sigma) via MLE
   - Alternatively: fit a mixture of 2 log-normals for better tail behavior
3. Update `SimulationConfig` defaults:
   - `avg_yearly_income`: empirical mean (~$52k for renters nationally)
   - `income_log_sigma`: empirical sigma (~0.7-0.8)
4. Optionally: support empirical CDF directly in `PhysicsEngine._init_tenants()`
   - Sample from empirical distribution rather than parametric
   - Store the PUMS income array and bootstrap from it

**Data source:**
- https://www.census.gov/programs-surveys/acs/microdata.html
- Or use `census` Python package for API access

**Validation:**
- Plot simulated income distribution vs PUMS empirical distribution
- Verify rent burden statistics match ACS estimates (~30% of renters cost-burdened)

**New file:** `data/pums_income_distribution.csv` or `data/calibration/pums_renters.parquet`

---

### 7.3 ZORI Rent Calibration
**Effort:** Small
**Dependencies:** None

Benchmark `initial_rent` and `marginal_cost` against Zillow Observed Rent Index (ZORI).

**Steps:**
1. Download ZORI data from Zillow Research
   - National or metro-level monthly rent index
   - Current ZORI ~$2,000/month (national median, varies by metro)
2. Set `initial_rent` to ZORI-derived value
   - National median: ~$2,000
   - Or pick a specific metro for the simulation (e.g., Chicago, Austin)
3. Calibrate `marginal_cost` from NMHC operating expense data:
   - Typical operating expenses = 40-50% of gross rent
   - `marginal_cost = initial_rent × 0.45` → ~$900/month
4. Update `SimulationConfig` defaults or document recommended values

**Validation:**
- Markup at initial_rent should be ~2.0-2.5 (consistent with real market data)
- Lerner Index at initial rent should be ~0.5-0.6

**Data source:**
- https://www.zillow.com/research/data/
- NMHC operating cost survey

---

### 7.4 Re-run Experiment at 10k Scale
**Effort:** Compute-bound
**Dependencies:** #7.1, #7.2, #7.3

After calibrating:
1. Retrain Control and Treatment models at 10k tenants with calibrated income/rent
2. Re-run the 50-episode experiment
3. Verify results are qualitatively similar to 1k-tenant runs
4. Report both scales in the paper (1k as development, 10k as main result)

---

## Acceptance Criteria
- [ ] PhysicsEngine runs at 10k tenants without performance degradation
- [ ] Income distribution calibrated from Census PUMS data
- [ ] Initial rent calibrated from ZORI
- [ ] Marginal cost calibrated from NMHC expense ratios
- [ ] Experiment results at 10k scale are qualitatively consistent with 1k scale
- [ ] Data sources and calibration methodology documented

## Estimated Effort
~3-4 days (PUMS data wrangling + scaling validation + retraining)
