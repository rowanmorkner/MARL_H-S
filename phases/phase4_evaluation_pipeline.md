# Phase 4: Evaluation Pipeline & Data Collection

## Goal
Build the experimental evaluation infrastructure: run 50 paired episodes of Control vs Treatment, collect panel data, and store structured results for statistical analysis.

## Prerequisites
- Phase 3 complete (trained Control and Treatment models)

---

## Tasks

### 4.1 Implement `scripts/run_experiment.py`
**File:** `scripts/run_experiment.py`
**Effort:** Medium
**Dependencies:** Phases 1-3

The main evaluation script that runs the paired experiment.

**CLI interface:**
```bash
uv run python scripts/run_experiment.py \
  --control-model models/control_final/ippo_model.zip \
  --hub-model models/treatment_final/hub_model.zip \
  --treatment-landlord-model models/treatment_final/landlord_model.zip \
  --num-episodes 50 \
  --num-steps 120 \
  --output-dir data/experiment_1 \
  --seed 42 \
  [--all-shared-simulation-flags]
```

**Algorithm:**
```
for episode_id in range(num_episodes):
    seed = base_seed + episode_id  # paired seeds

    # --- Control run ---
    env_control = HousingMarketEnv(config, seed=seed)
    Run 120 steps with trained IPPO agents
    Record landlord-month panel rows (condition="control")

    # --- Treatment run ---
    env_treatment = HubSpokeHousingMarketEnv(config, hub_policy=trained_hub, seed=seed)
    Run 120 steps with trained Treatment landlord agents
    Record landlord-month panel rows (condition="treatment")
    Record Hub recommendations and compliance

Save combined panel dataset
```

**Key: same seeds for both conditions** — this creates paired observations for within-episode comparison and eliminates between-episode variance in tenant draws, income distributions, etc.

---

### 4.2 Define Panel Dataset Schema
**Output format:** Parquet (for large datasets) + CSV (for inspection)

**Unit of analysis:** Landlord-Month

| Column | Type | Description |
|--------|------|-------------|
| `episode_id` | int | Episode identifier (0-49) |
| `timestep` | int | Month within episode (0-119) |
| `landlord_id` | int | Landlord identifier (0-N) |
| `condition` | str | "control" or "treatment" |
| `price` | float | Actual listed rent price |
| `hub_recommended_price` | float | Hub's recommended price (NaN for control) |
| `hub_recommendation_action` | int | Hub's recommended action index (NaN for control) |
| `landlord_action` | int | Landlord's chosen action (0-4) |
| `complied` | bool | Did landlord follow the rec? (NaN for control) |
| `occupancy` | float | Landlord's occupancy rate |
| `revenue` | float | Monthly revenue |
| `profit` | float | Revenue - costs |
| `vacancy_rate` | float | Market-wide vacancy rate |
| `market_mean_price` | float | Mean price across all landlords |
| `moves` | int | Number of tenant moves this month |
| `expiry_risk` | float | Fraction of tenants with expiring leases |
| `hub_algorithm` | int | Binary: 1 if Treatment, 0 if Control |
| `seed` | int | Episode seed (for reproducibility) |

**Derived columns (computed during analysis, not stored):**
- `lerner_index = (price - marginal_cost) / price`
- `markup = price / marginal_cost`
- `price_premium = (treatment_price - control_price) / control_price` (across paired episodes)

---

### 4.3 Update `scripts/collect_data.py` for Hub Support
**File:** `scripts/collect_data.py` (modify)
**Effort:** Small
**Dependencies:** Phase 1

Extend the existing data collection script to work with Hub models:

- Accept `--hub-model` flag
- Accept `--treatment-landlord-model` flag (separate from control model)
- When Hub model is provided, use `HubSpokeHousingMarketEnv` instead of `HousingMarketEnv`
- Log compliance data to DuckDB (new columns in `market_history`)
- Store Hub recommendation in infos

**New DuckDB columns for `market_history`:**
- `hub_recommendation` (int, nullable)
- `complied` (bool, nullable)
- `condition` (str: "control" or "treatment")

---

### 4.4 DuckDB Schema Extension
**File:** `src/db.py` (modify)
**Effort:** Small
**Dependencies:** None

Add new table or columns for experiment data:

**Option A (new table):** `experiment_panel`
- All columns from §4.2
- Indexed on (episode_id, timestep, landlord_id, condition)

**Option B (extend market_history):**
- Add nullable columns for Hub data
- Add `condition` and `episode_id` columns

Recommend **Option A** — keeps experiment data separate from ad-hoc run data.

---

### 4.5 Aggregate Tenant Metrics
**Effort:** Small
**Dependencies:** #4.1

For welfare analysis, also collect per-episode aggregate tenant metrics:

| Column | Description |
|--------|-------------|
| `episode_id` | Episode identifier |
| `timestep` | Month |
| `condition` | "control" or "treatment" |
| `mean_rent_burden` | Average rent/income across all tenants |
| `pct_cost_burdened` | % of tenants paying >30% of income |
| `homeless_count` | Number of unhoused tenants |
| `consumer_surplus` | Aggregate affordability headroom |
| `mean_tenant_utility` | Average utility of housed tenants |

Store as a separate table or file: `experiment_tenant_agg`.

---

### 4.6 Validation & Quick-Look Analysis
**Effort:** Small
**Dependencies:** #4.1

After running the experiment, perform quick validation:
- Both conditions have 50 × 120 × 5 = 30,000 landlord-month observations
- No NaN values in core columns (price, occupancy, revenue)
- Price distributions are reasonable (no all-zeros or all-ceiling)
- Compliance data exists for Treatment, is NaN for Control
- Seeds match between paired episodes

Generate quick-look summary:
- Mean price: Control vs Treatment
- Mean compliance rate across Treatment
- Mean vacancy: Control vs Treatment
- 95% CI for price difference

---

## Acceptance Criteria
- [ ] `run_experiment.py` produces paired panel data for 50 episodes
- [ ] Panel dataset matches schema (all columns, correct types)
- [ ] Paired seeds verified (same tenant draws for Control and Treatment)
- [ ] Data stored in Parquet + DuckDB
- [ ] Quick-look shows meaningful differences (or confirms null)
- [ ] Compliance data is correct (matches manual spot-checks)

## Estimated Effort
~2 days implementation + ~1 day compute for 50 episodes
