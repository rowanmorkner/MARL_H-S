# Design Document: Digital Cartels — Hub-and-Spoke Collusion in Rental Markets

## Research Question

**Does pooling private lease data through a central Hub algorithm result in higher rents compared to firms that only use public market data?**

### Hypotheses

- **H0 (Null):** Independent profit-maximizing algorithms and the Hub algorithm converge on similar prices, as the incentive to undercut competitors remains dominant.
- **H1 (Alternative):** The Hub agent, by leveraging aggregated private data on lease expirations and inventory, facilitates tacit collusion, producing equilibrium prices significantly above the competitive level and approaching monopoly pricing.

---

## Current State of the Project

### What's Built (Control Group Infrastructure)

The project has a fully functional **IPPO (Independent PPO)** simulation pipeline that serves as the **Control Group** for the experiment:

| Component | Status | Notes |
|-----------|--------|-------|
| `PhysicsEngine` (vectorized NumPy tenant sim) | **Complete** | McFadden logit with lease timers, switching costs, incumbency bonus, soft/hard affordability constraints, outside option |
| `HousingMarketEnv` (PettingZoo ParallelEnv) | **Complete** | 5-dim obs space, Discrete(5) action space, profit-based rewards |
| `BaseAgent` / `RandomAgent` / `OccupancyRuleAgent` | **Complete** | Heuristic baselines for calibration |
| `RLAgent` (SB3 PPO wrapper) | **Complete** | Loads trained model for evaluation |
| IPPO Training (`train_ippo.py`) | **Complete** | Shared-policy IPPO via SuperSuit, TensorBoard telemetry |
| Data Collection (`collect_data.py`) | **Complete** | Full tenant + market CSV export per timestep |
| Analysis Suite (`metrics.py`, `plots.py`, `report.py`) | **Complete** | HHI, markup, rent burden, price correlation, convergence detection, 13 plot types |
| Sanity Check (`sanity_check.py`) | **Complete** | Validates OccupancyRuleAgent produces reasonable market dynamics |
| Modal Hyperparameter Sweep (`sweep_modal.py`) | **Complete** | Cloud grid-search infrastructure |
| Tests (agents + physics) | **Complete** | ~40 unit/integration tests |

### What's Missing (for the Topic Proposal)

The entire **Treatment Group** — a two-level hierarchical MARL system where a Hub agent *recommends* prices and landlord agents *choose whether to follow or deviate*. This is the core contribution of the paper.

1. **Hub Agent** — a centralized PPO agent that sees all private data and outputs price recommendations
2. **Landlord agents with recommendation awareness** — modified IPPO agents whose observation space includes the Hub's recommendation, and who independently decide whether to follow or deviate
3. **Two-level training loop** — alternating optimization between the Hub policy and the landlord policies
4. **Hub-and-Spoke environment** — new PettingZoo env that orchestrates the two-level interaction
5. **Policy compliance tracking** — measuring adoption/defection rates
6. **Experimental protocol** — systematic Control vs Treatment comparison with statistical testing
7. **Scale-up to 10,000 tenants** — the proposal specifies 10k tenants (currently defaulting to 1k)
8. **Census PUMS / ZORI calibration** — income distributions from real data
9. **Panel regression analysis** — Fixed Effects model for hypothesis testing
10. **Lerner Index** — formal market power metric

---

## Two-Level Architecture

This is the central design of the project, adapted from the hierarchical MARL framework of Zheng et al. (2022).

### The Real-World Analogy

In the RealPage model:
1. Landlords **subscribe** to a pricing platform and share their private data (vacancy, lease schedules, revenue)
2. The platform **aggregates** this data and computes a **price recommendation** for each subscriber
3. Each landlord **sees** the recommendation and **decides** whether to follow it or set their own price
4. The platform's business model depends on landlords finding value in its recommendations — if they consistently ignore it, they cancel

The two-level architecture models this exactly. The Hub doesn't *control* prices — it *recommends* them. The strategic question is whether rational landlords will learn to follow recommendations that are collectively beneficial (collusive) even when short-term undercutting is tempting.

### Architecture Diagram

```
                  ┌──────────────────────────────────────┐
                  │          Hub Agent (PPO)              │
                  │                                      │
                  │  Observes: ALL private data           │
                  │    - every landlord's occupancy       │
                  │    - every landlord's lease expiries  │
                  │    - every landlord's revenue         │
                  │    - all current prices               │
                  │    - market-wide vacancy              │
                  │                                      │
                  │  Outputs: N price recommendations     │
                  │    (one Discrete(5) per landlord)     │
                  │                                      │
                  │  Reward: Σ(profit_i × compliance_i)  │
                  │    (earns nothing from defectors)     │
                  └──────────────┬───────────────────────┘
                                 │
                    recommendations flow down
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
     ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
     │  Landlord 0    │ │  Landlord 1    │ │  Landlord 2    │
     │    (PPO)       │ │    (PPO)       │ │    (PPO)       │
     │                │ │                │ │                │
     │ Observes:      │ │ Observes:      │ │ Observes:      │
     │  - own occ     │ │  - own occ     │ │  - own occ     │
     │  - own price   │ │  - own price   │ │  - own price   │
     │  - own expiry  │ │  - own expiry  │ │  - own expiry  │
     │  - mkt vacancy │ │  - mkt vacancy │ │  - mkt vacancy │
     │  - mkt price   │ │  - mkt price   │ │  - mkt price   │
     │  - HUB REC ◄───┤ │  - HUB REC ◄───┤ │  - HUB REC ◄───┤
     │                │ │                │ │                │
     │ Chooses:       │ │ Chooses:       │ │ Chooses:       │
     │  own action    │ │  own action    │ │  own action    │
     │  (may follow   │ │  (may follow   │ │  (may follow   │
     │   or deviate)  │ │   or deviate)  │ │   or deviate)  │
     └───────┬────────┘ └───────┬────────┘ └───────┬────────┘
             │                  │                  │
             ▼                  ▼                  ▼
     ┌─────────────────────────────────────────────────────┐
     │              HubSpokeHousingMarketEnv               │
     │              (PettingZoo ParallelEnv)                │
     │                                                     │
     │  Step sequence per month:                           │
     │    1. Hub observes full market state                 │
     │    2. Hub outputs N recommendations                 │
     │    3. Each landlord observes own state + rec         │
     │    4. Each landlord chooses action independently     │
     │    5. PhysicsEngine runs with ACTUAL chosen prices   │
     │    6. Rewards computed for Hub and landlords         │
     │                                                     │
     │   ┌───────────────────────────────────┐             │
     │   │         PhysicsEngine             │             │
     │   │   (identical to Control Group)    │             │
     │   └───────────────────────────────────┘             │
     └─────────────────────────────────────────────────────┘


Control Group (for comparison — already built):

  ┌─────────┐  ┌─────────┐  ┌─────────┐
  │ PPO_0   │  │ PPO_1   │  │ PPO_2   │   ... N independent agents
  │ (own    │  │ (own    │  │ (own    │       each sees only own
  │  data)  │  │  data)  │  │  data)  │       data + public prices
  └────┬────┘  └────┬────┘  └────┬────┘       NO recommendation
       │            │            │
       ▼            ▼            ▼
  ┌──────────────────────────────────┐
  │      HousingMarketEnv            │
  │      (PettingZoo ParallelEnv)    │
  │   ┌───────────────────────────┐  │
  │   │     PhysicsEngine         │  │  ← SAME physics
  │   └───────────────────────────┘  │
  └──────────────────────────────────┘
```

### Detailed Design: Observation Spaces

#### Hub Agent Observation

The Hub sees the **full private state** of every landlord in the network. This is its information advantage — the very thing that makes hub-and-spoke arrangements potentially anticompetitive.

```
Hub obs: Box(4*N + 3)

Per-landlord block (4 dims × N landlords, flattened):
  [occupancy_i, price_norm_i, expiry_risk_i, revenue_norm_i]

  - occupancy_i:   fraction of landlord i's units occupied (0–1)
  - price_norm_i:  landlord i's current price / price_ceiling (0–1)
  - expiry_risk_i: fraction of landlord i's tenants with expiring leases (0–1)
  - revenue_norm_i: landlord i's revenue / expected_revenue (0–1, clipped)

Market globals (3 dims):
  [market_vacancy, mean_price_norm, total_revenue_norm]

Example for N=5: Box(23,)
```

#### Hub Agent Action

```
Hub action: MultiDiscrete([5] * N)

Outputs one recommended price adjustment per landlord:
  0 = recommend Panic Cut (-5%)
  1 = recommend Small Cut (-1%)
  2 = recommend Hold (0%)
  3 = recommend Small Hike (+1%)
  4 = recommend Aggressive Hike (+5%)
```

These are **recommendations only**. The landlords make the final pricing decision.

#### Landlord Agent Observation (Treatment Group)

The landlord observation space is **extended from 5 dims to 6 dims** — the original 5 features from the Control Group, plus the Hub's recommendation:

```
Landlord obs (Treatment): Box(6,)

  Dim 0: my_occupancy        (same as Control)
  Dim 1: my_avg_rent_norm    (same as Control)
  Dim 2: my_expiry_risk      (same as Control)
  Dim 3: market_mean_price   (same as Control)
  Dim 4: market_vacancy      (same as Control)
  Dim 5: hub_recommendation  (NEW — normalized 0–1, maps from Discrete(5))
```

The recommendation is encoded as a continuous value: `hub_rec / 4.0` so that 0.0 = panic cut, 0.25 = small cut, 0.5 = hold, 0.75 = small hike, 1.0 = aggressive hike. This gives the landlord's policy network a smooth signal to learn from.

#### Landlord Agent Action

```
Landlord action: Discrete(5)  — same as Control Group

  0 = Panic Cut (-5%)
  1 = Small Cut (-1%)
  2 = Hold (0%)
  3 = Small Hike (+1%)
  4 = Aggressive Hike (+5%)
```

The landlord's action space is identical to the Control Group. The only difference is that the landlord *also sees the Hub's recommendation* in its observation. Whether it follows or deviates is entirely learned behavior.

### Detailed Design: Reward Functions

#### Hub Reward

The Hub is a platform business. Its revenue comes from subscriptions, and landlords only subscribe if the Hub's recommendations are profitable to follow. The Hub's reward must incentivize it to make recommendations that landlords will actually adopt:

```
hub_reward = Σ_i (landlord_profit_i × compliance_i)) / reward_norm
```

Where:
- `landlord_profit_i = revenue_i - marginal_cost × units_per_landlord`
- `compliance_i = 1.0 if landlord_i's action == hub_recommendation_i, else 0.0`
- `reward_norm` = expected total profit at initial rent (same normalization as IPPO)


**Why this reward works:**
- If the Hub recommends a price hike and the landlord follows, the Hub only benefits if the landlord is actually profitable — recommending unprofitable hikes is self-defeating
- If a landlord defects, the Hub gets zero reward from that landlord *regardless* of whether the defection was profitable — this incentivizes the Hub to make recommendations that are attractive enough to follow
- The Hub cannot simply recommend monopoly prices if landlords would defect and undercut — it must find the sweet spot where recommendations are collectively profitable AND individually rational to follow

Alternate options for the Hub reward could include: 

1. **superlinerar byt bounded - power law**
- `hub_reward = (Σ_i (landlord_profit_i × compliance_i))^α / reward_norm` 
- where α > 1 to incentivize higher profits more strongly, but the reward is still bounded by the normalization factor. This could encourage the Hub to find recommendations that lead to higher profits, not just marginally better than the Control.

2. **compliance rate bonus** — a small bonus proportional to the overall compliance rate, independent of profit magnitude
- compliance_rate = Σ_i compliance_i / N
- hub_reward = base_linear_reward × (1 + β × max(0, compliance_rate - τ))
- Where τ is your threshold (e.g., 0.5) and β controls the bonus magnitude. This explicitly tells the model "partial compliance isn't enough" without distorting the reward landscape at low compliance where it still needs to learn.

3. **Multiplicative reward** — reward is zero if compliance is zero, but grows multiplicatively with profit and compliance
- hub_reward = base_linear_reward × compliance_rate^γ 
- This penalizes fragmented compliance naturally — if only half comply, the whole reward gets scaled down by 0.5^γ. With γ = 2 you'd multiply by 0.25 at 50% compliance vs 1.0 at full compliance.

> Note: Start with this reward (Option A) for the main experiment. As a robustness check, we may explore Option B where the Hub also gets a small bonus for high compliance rates independent of profit level.

#### Landlord Reward (Treatment Group)

Identical to the Control Group:


```
profit = revenue_i - marginal_cost × units_per_landlord
expected_revenue = initial_rent × num_tenants / num_landlords
expected_cost = marginal_cost × units_per_landlord
reward_norm = max(expected_revenue - expected_cost, 1.0)
landlord_reward = profit / reward_norm
```

Landlords maximize their own profit. They have **no intrinsic incentive** to follow the Hub. The only reason to follow is if the policy learns that doing so leads to better outcomes (i.e., the Hub's recommendations are good for business).

### Detailed Design: Two-Level Training Loop

The Hub and landlord policies must be **co-trained** since their strategies are interdependent: the Hub's optimal recommendation depends on how landlords respond, and landlords' optimal response depends on the quality of recommendations.

#### Alternating Optimization (Zheng et al. 2022)

```
for outer_epoch in range(num_outer_epochs):

    # --- Phase 1: Train landlord policies (Hub frozen) ---
    # Hub policy is fixed. Landlords learn to respond to current Hub recs.
    # This is standard IPPO training on the HubSpokeHousingMarketEnv,
    # with the Hub acting deterministically from its frozen policy.
    freeze(hub_policy)
    for inner_step in range(landlord_training_steps):
        # Landlords see Hub recs in obs, learn whether following pays off
        train_ippo(landlord_policies, env_with_frozen_hub)

    # --- Phase 2: Train Hub policy (landlords frozen) ---
    # Landlord policies are fixed. Hub learns what recommendations
    # landlords will actually follow given their current strategies.
    freeze(landlord_policies)
    for inner_step in range(hub_training_steps):
        # Hub sees full market state, outputs recs, observes compliance
        train_ppo(hub_policy, env_with_frozen_landlords)
```

**Why alternating, not simultaneous?**
- Simultaneous training leads to non-stationarity — each agent's environment is changing as the other learns, making convergence unreliable
- Alternating gives each level a stable target to optimize against
- This is the standard approach in hierarchical MARL (Zheng et al. 2022) and in GANs (similar two-player optimization)

#### Training Schedule

Each "outer epoch" consists of:
1. **Landlord phase:** ~50k–100k timesteps of IPPO training with frozen Hub
2. **Hub phase:** ~50k–100k timesteps of single-agent PPO training with frozen landlords
3. Repeat for ~10–20 outer epochs (total ~1M–2M timesteps per level)

The exact schedule should be tuned — if landlords converge fast but the Hub is slow (or vice versa), the phase durations can be asymmetric. TensorBoard telemetry will guide this.

### Detailed Design: Step Sequence Within the Environment

Each monthly step in `HubSpokeHousingMarketEnv` proceeds as:

```
1. Build Hub observation (full private data for all N landlords)
2. Hub policy outputs N recommendations (one per landlord)
3. Build landlord observations (own data + hub rec injected as dim 5)
4. Each landlord policy outputs its own action independently
5. Apply ACTUAL landlord actions as price multipliers (not the Hub recs)
6. PhysicsEngine.step() runs with actual prices → tenant decisions
7. Compute landlord rewards (own profit, same as Control)
8. Compute Hub reward (sum of profit × compliance)
9. Record compliance flags (did landlord_i follow rec_i?)
10. Return observations, rewards, terminated, truncated, infos
```

The `infos` dict for each landlord should include:
- `hub_recommendation`: what the Hub recommended (for logging/analysis)
- `complied`: boolean, whether the landlord followed the rec
- `recommended_price`: the dollar price the Hub was recommending

### What "Compliance" Means

A landlord **complies** when its chosen action matches the Hub's recommended action:

```python
complied_i = (landlord_action_i == hub_recommendation_i)
```

This is a strict match (same discrete action index). We could also consider a "soft compliance" measure (e.g., landlord chose a hike when Hub recommended a hike, even if different magnitude), but strict matching is cleaner for the primary analysis.

The **compliance rate** for an episode is:

```
compliance_rate = total_compliances / (num_landlords × num_steps)
```

This is a key output metric. High compliance + high prices = evidence of hub-and-spoke collusion. Low compliance = the Hub mechanism fails to coordinate, supporting H0.

---

## Implementation Plan

### Phase 1: Hub-and-Spoke Environment and Agents

**Goal:** Build the two-level MARL infrastructure.

#### 1.1 `HubSpokeHousingMarketEnv`

A new PettingZoo `ParallelEnv` that wraps the same `PhysicsEngine` but adds the Hub as an additional agent in the step loop.

**Key implementation details:**
- Agent list: `["hub"] + ["landlord_0", ..., "landlord_N"]`
- The Hub is **not** a PettingZoo agent in the traditional sense — it acts at a different level. Implementation options:
  - **Option A:** Make the Hub a regular PettingZoo agent with a different obs/action space. Simpler integration with SuperSuit/SB3 but the Hub gets "stepped" like a landlord.
  - **Option B (Recommended):** The Hub is an **external policy** that the env calls internally. The PettingZoo env only exposes landlord agents. The Hub's forward pass happens inside the env's `step()` method before landlord observations are built. This is cleaner because:
    - The existing IPPO training machinery works unchanged for the landlord level
    - The Hub is trained separately with its own training loop
    - The env simply takes a `hub_policy` at construction time and calls it each step

**Recommended approach (Option B):**

```python
class HubSpokeHousingMarketEnv(ParallelEnv):
    """Two-level env: Hub recommends, landlords decide."""

    def __init__(self, config, hub_policy=None):
        # hub_policy: a callable(obs) -> actions, or None (no Hub = Control)
        # When hub_policy is None, landlord obs dim 5 is always 0.5 (Hold)
        self._hub_policy = hub_policy
        ...

    def step(self, landlord_actions):
        # 1. Build Hub obs from current market state
        # 2. Get Hub recs: self._hub_policy(hub_obs)
        # 3. Inject recs into landlord obs for NEXT step
        # 4. Apply landlord_actions (NOT hub recs) to prices
        # 5. Run PhysicsEngine
        # 6. Compute rewards
        ...
```

This way the env looks like a standard multi-agent env to the landlord training code, and the Hub is trained in a separate loop where the env is wrapped to expose the Hub's interface.

#### 1.2 `HubAgent`

Wrapper class for the Hub's PPO policy, analogous to `RLAgent`:

```python
class HubAgent:
    """Centralized pricing recommendation agent."""

    def __init__(self, model_path, num_landlords, ...):
        self._model = PPO.load(model_path)
        self._num_landlords = num_landlords

    def recommend(self, hub_obs) -> np.ndarray:
        """Return array of N recommended actions."""
        action, _ = self._model.predict(hub_obs, deterministic=True)
        return action  # shape: (num_landlords,)
```

#### 1.3 Hub Training Wrapper

For training the Hub, we need a **Gymnasium env that exposes the Hub's interface**:

```python
class HubTrainingEnv(gymnasium.Env):
    """Single-agent env for training the Hub policy.

    Wraps HubSpokeHousingMarketEnv but:
    - Observation = Hub's full-market observation
    - Action = Hub's N recommendations
    - Reward = Hub's compliance-weighted profit reward
    - Landlord policies are frozen and run internally
    """

    def __init__(self, config, frozen_landlord_policies):
        self.observation_space = Box(4*N + 3)
        self.action_space = MultiDiscrete([5]*N)
        ...

    def step(self, hub_action):
        # 1. Inject hub_action as recommendations
        # 2. Build landlord obs (including the rec)
        # 3. Run frozen landlord policies to get their actions
        # 4. Apply landlord actions to PhysicsEngine
        # 5. Compute hub_reward = Σ(profit_i × compliance_i)
        ...
```

### Phase 2: Two-Level Training Script

**Goal:** Implement the alternating optimization loop.

#### `scripts/train_two_level.py`

```
Usage:
  uv run python scripts/train_two_level.py \
    --outer-epochs 15 \
    --landlord-steps 100000 \
    --hub-steps 100000 \
    [--all-shared-simulation-flags]
```

The script:
1. Initializes random landlord policies (shared-parameter IPPO, same as Control)
2. Initializes random Hub policy
3. For each outer epoch:
   a. Freezes Hub, trains landlords for `--landlord-steps` against the fixed Hub
   b. Freezes landlords, trains Hub for `--hub-steps` against the fixed landlords
   c. Logs telemetry: compliance rate, mean prices, Hub reward, landlord rewards
4. Saves both Hub and landlord models

**Convergence criteria:**
- Landlord policies have stabilized (reward variance < threshold)
- Hub compliance rate has stabilized (not trending up or down)
- Price levels have stabilized (coefficient of variation < threshold)

### Phase 3: Experimental Protocol

#### 3.1 Three-Phase Experiment

**Phase A — Calibration:**
- Run `OccupancyRuleAgent` simulations to verify realistic churn and vacancy rates
- Validate: vacancy rate 5–10%, monthly churn ~8%, rent burden distributions plausible
- Already partially done via `sanity_check.py` — extend with additional validation
- Document calibration results as a baseline

**Phase B — Training (≥1M timesteps per level):**
- **Control:** Train IPPO agents (independent PPO, partial information, **no Hub recommendation in obs**). Already implemented — this is the existing `train_ippo.py` pipeline with `HousingMarketEnv`.
- **Treatment:** Train two-level system (Hub + landlords with rec in obs) via alternating optimization. New `train_two_level.py`.
- Both use identical PhysicsEngine / tenant parameters — the only difference is whether landlords see a Hub recommendation
- Monitor convergence via TensorBoard (extend `EconTelemetryCallback` for Hub-specific metrics)

**Phase C — Evaluation (50 episodes × 120 months):**
- New script: `scripts/run_experiment.py`
- For each of 50 episodes (same seeds across conditions):
  - **Control run:** trained IPPO landlords, `HousingMarketEnv`, no Hub
  - **Treatment run:** trained Hub + trained landlords, `HubSpokeHousingMarketEnv`
- Outputs: pooled CSV panel dataset for regression analysis

#### 3.2 Panel Dataset Schema

Unit of analysis = **Landlord-Month**:

| Column | Description |
|--------|-------------|
| `episode_id` | Episode identifier (1–50) |
| `timestep` | Month within episode (0–119) |
| `landlord_id` | Landlord identifier |
| `condition` | "control" or "treatment" |
| `price` | Actual listed rent price |
| `hub_recommended_price` | Hub's recommended price (NaN for control) |
| `complied` | Boolean: did landlord follow the rec? (NaN for control) |
| `occupancy` | Occupancy rate |
| `revenue` | Monthly revenue |
| `vacancy_rate` | Market-wide vacancy |
| `hub_algorithm` | Binary: 1 if Treatment, 0 if Control |
| `moves` | Number of tenant moves this month |
| `expiry_risk` | Fraction of tenants with expiring leases |

Fixed Effects regression:
```
Price_it = β₀ + β₁·HubAlgorithm_t + γ·X_it + α_i + ε_it
```

A statistically significant positive β₁ provides evidence of algorithmic collusion.

### Phase 4: Scale and Calibration

#### 4.1 Scale to 10,000 Tenants

The topic proposal specifies 10,000 tenants. The `PhysicsEngine` is already vectorized NumPy, so this should work without architectural changes.

**Performance considerations:**
- Tenant CSV at 10k × 120 steps = 1.2M rows per episode × 50 episodes = 60M rows
- Aggregate tenant data to landlord-level at export time (the regression uses landlord-month)
- Write detailed tenant snapshots only for welfare analysis (e.g., first/last step, or every 12th step)
- Consider Parquet format for large-scale runs

#### 4.2 Census PUMS Income Calibration

Replace the synthetic log-normal income distribution with empirical moments from 2024 U.S. Census PUMS:
- Download PUMS microdata for renter households
- Fit a log-normal (or mixture) to the observed distribution
- Update `SimulationConfig` defaults for `avg_yearly_income` and `income_log_sigma`
- Optionally: use the empirical CDF directly for tenant initialization

#### 4.3 ZORI Rent Calibration

Benchmark `initial_rent` and `marginal_cost` against Zillow Observed Rent Index:
- Use ZORI to set realistic starting rent levels
- Calibrate `marginal_cost` as a fraction of market rent (~40–50% based on NMHC operating expense ratios)

### Phase 5: Analysis and Metrics

#### 5.1 New Metrics

Add to `src/analysis/metrics.py`:

- **Lerner Index:** `L = (P - MC) / P` — 0 = competitive, approaches 1 = monopoly
- **Compliance rate:** fraction of (landlord, timestep) pairs where landlord followed Hub rec
- **Compliance-conditioned price analysis:** average price when complying vs. defecting
- **Welfare loss:** consumer surplus difference between Control and Treatment
- **Price premium:** `(mean_treatment_price - mean_control_price) / mean_control_price`
- **Defection profit:** was defecting more profitable than following in each instance?

#### 5.2 Statistical Analysis Script

`scripts/statistical_analysis.py`:
- Load panel datasets from Control and Treatment evaluation runs
- Run Fixed Effects regression via `linearmodels` or `statsmodels`
- Compute β₁ coefficient, p-value, confidence intervals
- Robustness checks: clustered standard errors, different FE specs
- Output: regression tables in LaTeX format

#### 5.3 Extended Plots

Add to `src/analysis/plots.py`:

- **Control vs Treatment price trajectory overlay** — most important visual
- **Compliance rate over time** — does following increase as training converges?
- **Lerner Index comparison** (box plots or time series)
- **Welfare loss over time** (consumer surplus gap)
- **Treatment effect distribution** across episodes (histogram of price premiums)
- **Defection analysis** — when landlords deviate, what do they choose and what happens?

### Phase 6: Robustness and Extensions

#### 6.1 Mixed-Market Scenarios (Partial Hub Adoption)

What happens when *some* landlords subscribe to the Hub and others don't?
- Run scenarios with 2/5, 3/5, 4/5 Hub adoption rates
- Non-subscribers act as independent IPPO agents (no rec in obs)
- Tests whether partial adoption is sufficient for supra-competitive pricing
- This directly mirrors real markets where not all firms use the same platform

#### 6.2 Hub Reward Variant (Option B)

As a robustness check, test an alternative Hub reward:
```
hub_reward_B = α × Σ(profit_i × compliance_i) + (1-α) × compliance_rate × bonus
```
Where the Hub also gets a bonus proportional to overall compliance rate, independent of profit magnitude. This models a Hub that values market share (subscription count) in addition to subscriber profitability.

#### 6.3 Sensitivity Analysis

Sweep key parameters:
- Number of landlords (3, 5, 10) — does concentration matter?
- Excess supply ratio (0%, 5%, 15%) — does market tightness amplify collusion?
- Switching cost (low, medium, high) — does tenant lock-in enable exploitation?
- Logit temperature — does tenant rationality affect outcomes?

The existing `sweep_modal.py` infrastructure can be adapted.

---

## Detailed Action Items and Priority

### P0 — Critical Path (Must Have for Paper)

| # | Task | Effort | Dependencies |
|---|------|--------|-------------|
| 1 | Implement `HubSpokeHousingMarketEnv` (two-level PettingZoo env with Hub as external policy) | Large | None |
| 2 | Implement `HubTrainingEnv` (Gymnasium wrapper exposing Hub's single-agent interface) | Medium | #1 |
| 3 | Implement `HubAgent` wrapper class | Small | None |
| 4 | Implement `scripts/train_two_level.py` (alternating optimization loop) | Large | #1, #2, #3 |
| 5 | Extend `EconTelemetryCallback` for Hub metrics (compliance rate, Hub reward, rec distribution) | Small | #1 |
| 6 | Train Control agents (IPPO, existing pipeline) to convergence | Compute | Existing infra |
| 7 | Train Treatment system (Hub + landlords, two-level) to convergence | Compute | #4 |
| 8 | Implement `scripts/run_experiment.py` (50-episode paired evaluation) | Medium | #1, #3 |
| 9 | Implement panel regression analysis (`scripts/statistical_analysis.py`) | Medium | #8 |
| 10 | Add Control vs Treatment comparison plots + compliance plots | Small | #8 |
| 11 | Add Hub/compliance support to `scripts/collect_data.py` | Small | #1, #3 |
| 12 | Write tests for `HubSpokeHousingMarketEnv`, `HubTrainingEnv`, `HubAgent` | Medium | #1, #2, #3 |

### P1 — Important (Strengthens Paper)

| # | Task | Effort | Dependencies |
|---|------|--------|-------------|
| 13 | Scale to 10,000 tenants + performance profiling | Medium | None |
| 14 | Census PUMS income calibration | Medium | None |
| 15 | ZORI rent calibration | Small | None |
| 16 | Lerner Index + welfare loss + defection profit metrics | Small | #8 |
| 17 | Sensitivity sweeps (landlords, supply, switching cost) | Medium | #8 |
| 18 | Implement `HubAttentionExtractor` + `--hub-arch` CLI flag | Medium | #4 |

### P2 — Nice to Have (Extensions)

| # | Task | Effort | Dependencies |
|---|------|--------|-------------|
| 19 | Mixed-market scenarios (partial Hub adoption, some landlords unsubscribed) | Medium | #8 |
| 20 | Hub reward Option B robustness check | Small | #4 |
| 21 | LaTeX regression table export | Small | #9 |
| 22 | N=10/N=20 experiments with attention extractor | Medium | #18 |

---

## Key Design Principles

1. **The Hub recommends; landlords decide.** This is the fundamental architectural choice. The Hub cannot force prices — it can only make suggestions. Whether landlords follow is emergent learned behavior, not a mechanism parameter.

2. **Isolate the treatment variable.** The *only* difference between Control and Treatment is the presence of the Hub recommendation in the landlord's observation space (dim 5). Same physics engine, same landlord reward function, same action space. This ensures β₁ captures the causal effect of the Hub mechanism.

3. **Compliance is the key signal.** High prices alone don't prove collusion — the market might just converge to high prices independently. The smoking gun is high prices *plus* high compliance — landlords following Hub recommendations that are collectively supra-competitive.

4. **Alternating optimization for stability.** Co-training the Hub and landlords simultaneously leads to non-stationary environments. Alternating freezing (Zheng et al. 2022) gives each level a stable target to learn against.

5. **Statistical rigor.** 50 paired episodes with Fixed Effects regression, not eyeballing one trajectory. The experimental protocol must produce data that supports formal hypothesis testing with proper standard errors.

---

## File Structure (New/Modified)

```
src/
  agents/
    hub_agent.py                  ← NEW: Hub agent wrapper (recommend() interface)
    hub_attention.py              ← NEW (P1): Attention-based feature extractor for Hub policy
  environment/
    hub_spoke_env.py              ← NEW: Two-level PettingZoo env (landlords as agents, Hub as external policy)
    hub_training_env.py           ← NEW: Gymnasium wrapper for Hub-level training (landlords frozen internally)
  analysis/
    metrics.py                    ← MODIFY: add Lerner Index, compliance metrics, welfare loss, defection analysis
    plots.py                      ← MODIFY: add comparison plots, compliance plots
    statistical.py                ← NEW: panel regression, hypothesis testing

scripts/
  train_two_level.py              ← NEW: alternating optimization training loop
  run_experiment.py               ← NEW: 50-episode paired evaluation for both conditions
  statistical_analysis.py         ← NEW: regression analysis + table export
  collect_data.py                 ← MODIFY: add Hub model support, compliance logging

tests/
  test_hub_spoke_env.py           ← NEW: two-level environment tests
  test_hub_training_env.py        ← NEW: Hub training wrapper tests
  test_hub_agent.py               ← NEW: Hub agent tests
```

---

## Timeline Recommendation

1. **Two-level infrastructure** (#1–#5, #12) — build and test the Hub-and-Spoke env, training wrapper, and Hub agent
2. **Training runs** (#6–#7) — computationally expensive, start early once infrastructure is solid
3. **Evaluation pipeline** (#8, #11) — collect the 50-episode panel data
4. **Statistical analysis** (#9–#10, #16) — the actual paper results
5. **Calibration** (#13–#15) — strengthens external validity
6. **Robustness** (#17–#22) — addresses reviewer concerns

---

## Planned Upgrade: Attention-Based Hub Feature Extractor

### Motivation

The default Hub policy is an `MlpPolicy` — a flat MLP that takes the concatenated `4*N + 3` observation vector. This works at N=5 (23 dims), but has two limitations:

1. **Scalability:** At N=20, the obs is 83 dims and the MLP must learn landlord-position-specific weights. It doesn't generalize across landlord counts.
2. **Inductive bias:** The Hub should reason about *relationships between landlords* (e.g., "landlord 2 is about to lose tenants and landlord 4 has high vacancy — recommend a cut for 2 and a hold for 4"). A flat MLP has no structural incentive to learn relational patterns. It must discover from scratch that landlord positions are interchangeable.

### Design

A custom SB3 feature extractor that treats the Hub's observation as a **set of landlord embeddings** rather than a flat vector:

```python
class HubAttentionExtractor(BaseFeaturesExtractor):
    """Attention-based feature extractor for the Hub agent.

    Reshapes flat obs into N landlord vectors, runs self-attention
    to learn relational patterns, then concats market globals.
    Produces a fixed-size embedding regardless of N.
    """

    def __init__(self, observation_space, num_landlords, embed_dim=32, num_heads=2):
        # Output size is fixed: embed_dim + market_globals_dim
        super().__init__(observation_space, features_dim=embed_dim + 3)
        self.num_landlords = num_landlords
        self.landlord_proj = nn.Linear(4, embed_dim)           # project each landlord's 4 features
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.globals_proj = nn.Linear(3, 3)                    # pass-through or small transform

    def forward(self, obs):
        # obs shape: (batch, 4*N + 3)
        landlord_feats = obs[:, :4*self.num_landlords].reshape(-1, self.num_landlords, 4)
        market_globals = obs[:, 4*self.num_landlords:]

        # Project landlord features into embedding space
        x = self.landlord_proj(landlord_feats)                 # (batch, N, embed_dim)

        # Self-attention over landlords
        attn_out, _ = self.attention(x, x, x)                 # (batch, N, embed_dim)

        # Pool across landlords (mean pool — permutation invariant)
        pooled = attn_out.mean(dim=1)                          # (batch, embed_dim)

        # Concat with market globals
        globals_out = self.globals_proj(market_globals)         # (batch, 3)
        return torch.cat([pooled, globals_out], dim=-1)        # (batch, embed_dim + 3)
```

### Why This Is a Drop-In Swap

SB3's PPO accepts custom feature extractors via `policy_kwargs`:

```python
# Current (flat MLP) — used during initial development
PPO("MlpPolicy", hub_env, policy_kwargs={"net_arch": [64, 64]})

# Upgraded (attention) — swap in when ready, nothing else changes
PPO("MlpPolicy", hub_env, policy_kwargs={
    "features_extractor_class": HubAttentionExtractor,
    "features_extractor_kwargs": {"num_landlords": N, "embed_dim": 32, "num_heads": 2},
    "net_arch": [64, 64],  # policy/value heads after the extractor
})
```

No changes to:
- The environment (same obs space, same action space)
- The training loop (same `train_two_level.py`)
- The data pipeline (same CSV schema)
- The evaluation scripts (same `run_experiment.py`)
- The `HubAgent` wrapper (still calls `model.predict()`)

### Benefits Beyond Scalability

Even at N=5, the attention extractor provides:
- **Permutation equivariance:** The Hub learns that landlord identity doesn't matter — only their *features* do. A pattern learned for "the landlord with high vacancy" applies regardless of which index that landlord occupies.
- **Relational reasoning:** Self-attention naturally captures pairwise interactions (e.g., "two landlords with expiring leases at the same time" → coordinate their recommendations).
- **Transfer across N:** A Hub trained with N=5 could potentially be fine-tuned for N=10 without retraining from scratch, since the per-landlord processing is shared.

### Implementation Plan

- **Phase 1 (current):** Build everything with `MlpPolicy` and N=5. Get the two-level loop working, validated, and producing results.
- **Phase 2 (upgrade):** Implement `HubAttentionExtractor` in `src/agents/hub_attention.py`, add it as a CLI flag (`--hub-arch mlp|attention`) to `train_two_level.py`, and compare training curves.
- **Phase 3 (optional):** Run N=10 and N=20 experiments with the attention extractor to study how collusion dynamics change with market concentration.

---

## Open Questions / Risks

1. **Two-level training stability:** Alternating optimization can oscillate if the phases are too short or the learning rates are mismatched. May need to experiment with phase lengths, learning rate schedules, or entropy bonuses to stabilize.

2. **Hub observation space scales with N:** At `4*N + 3`, the Hub's obs grows linearly with landlord count. For N=5 this is fine (23 dims), but for N=20+ a flat MLP must memorize positional landlord indices, which is both sample-inefficient and brittle. **Planned upgrade:** swap the default `MlpPolicy` feature extractor for a custom `HubAttentionExtractor` (see §Planned Upgrade below). This is a drop-in change at the SB3 `policy_kwargs` level — no env, training loop, or data pipeline changes required.

3. **Compliance incentive balance:** If the Hub reward weights compliance too heavily, it might learn to recommend whatever landlords already want to do (trivial compliance). If it weights profit too heavily, it might recommend monopoly prices that landlords ignore. The `profit × compliance` product should balance this, but it needs empirical validation.

4. **Landlord obs dim change:** Treatment landlords have 6-dim obs vs Control's 5-dim obs. This means the Treatment landlord policies are not directly comparable to Control policies at the weight level. Comparison must be at the *outcome* level (prices, welfare, etc.), not the policy level. This is fine for the regression analysis but worth noting.

5. **Compute budget:** Two-level training is ~2× the compute of standard IPPO (training both levels). With the Modal sweep infrastructure this should be manageable, but training time estimates should account for the alternating loop.
