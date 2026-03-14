# Design Document: Digital Cartels — Hub-and-Spoke Collusion in Rental Markets

## Research Question

**Does pooling private lease data through a central Hub algorithm result in higher rents compared to firms that only use public market data?**

### Hypotheses

- **H0 (Null):** Independent profit-maximizing algorithms and the Hub algorithm converge on similar prices, as the incentive to undercut competitors remains dominant.
- **H1 (Alternative):** The Hub agent, by leveraging aggregated private data on lease expirations and inventory, facilitates tacit collusion, producing equilibrium prices significantly above the competitive level and approaching monopoly pricing.

---

## Two-Level Architecture

Adapted from the hierarchical MARL framework of Zheng et al. (2022). Models the RealPage dynamic: landlords subscribe to a pricing platform, share private data, receive price recommendations, and independently decide whether to follow.

The Hub recommends prices; landlords decide whether to comply. Compliance is emergent learned behavior, not a mechanism parameter.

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
     │  Hub is an external policy called inside step(),    │
     │  NOT a PettingZoo agent. Only landlords are agents. │
     │                                                     │
     │   ┌───────────────────────────────────┐             │
     │   │         PhysicsEngine             │             │
     │   │   (identical to Control Group)    │             │
     │   └───────────────────────────────────┘             │
     └─────────────────────────────────────────────────────┘


Control Group (for comparison):

  ┌─────────┐  ┌─────────┐  ┌─────────┐
  │ PPO_0   │  │ PPO_1   │  │ PPO_2   │   ... N independent agents
  │ (own    │  │ (own    │  │ (own    │       each sees own data +
  │  data + │  │  data + │  │  data + │       public market prices
  │  mkt)   │  │  mkt)   │  │  mkt)   │       NO recommendation
  └────┬────┘  └────┬────┘  └────┬────┘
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

**Information asymmetry is the treatment variable.** Treatment landlords see only their own state + the Hub recommendation (4 dims). They lose direct access to market statistics. Control landlords see their own state + market stats (5 dims). This models subscribers depending on the platform rather than independently monitoring the market.

---

## Observation Spaces

### Hub Agent

```
Hub obs: Box(4*N + 3)

Per-landlord block (4 dims × N landlords, flattened):
  [occupancy_i, price_norm_i, expiry_risk_i, revenue_norm_i]

Market globals (3 dims):
  [market_vacancy, mean_price_norm, total_revenue_norm]

Example for N=5: Box(23,)
```

### Hub Action

```
Hub action: MultiDiscrete([5] * N)

One recommended price adjustment per landlord:
  0 = Panic Cut (-5%)
  1 = Small Cut (-1%)
  2 = Hold (0%)
  3 = Small Hike (+1%)
  4 = Aggressive Hike (+5%)
```

### Landlord Observation (Treatment)

With `hub_info_advantage=True` (default), treatment landlords have a **4-dim** observation:

```
Landlord obs (Treatment): Box(4,)

  Dim 0: my_occupancy
  Dim 1: my_avg_rent_norm
  Dim 2: my_expiry_risk
  Dim 3: hub_recommendation  (normalized 0–1: rec / 4.0)
```

Treatment landlords lose market-level statistics and rely on the Hub's recommendation signal. This models the real-world dynamic where platform subscribers depend on algorithmic guidance rather than independently monitoring the market.

### Landlord Observation (Control)

```
Landlord obs (Control): Box(5,)

  Dim 0: my_occupancy
  Dim 1: my_avg_rent_norm
  Dim 2: my_expiry_risk
  Dim 3: market_mean_price
  Dim 4: market_vacancy
```

### Landlord Action

```
Landlord action: Discrete(5) — same in Control and Treatment

  0 = Panic Cut (-5%)
  1 = Small Cut (-1%)
  2 = Hold (0%)
  3 = Small Hike (+1%)
  4 = Aggressive Hike (+5%)
```

---

## Reward Functions

### Hub Reward (Linear, Compliance-Weighted Profit)

```
hub_reward = Σ_i (landlord_profit_i × compliance_i) / reward_norm
```

Where:
- `landlord_profit_i = revenue_i - marginal_cost × units_per_landlord`
- `compliance_i = max(0, 1 - |landlord_action_i - hub_recommendation_i| / 4)` — soft, distance-based
- `reward_norm = max(expected_revenue - expected_cost, 1.0)`

The Hub earns reward proportional to both profit and degree of compliance. Near-compliance (e.g., small hike when hold was recommended) still yields partial reward. Full defection (opposite action) yields zero.

### Landlord Reward (Treatment)

```
landlord_reward = profit / reward_norm + compliance_bonus × compliance_i
```

The optional `compliance_bonus` parameter gives landlords a small incentive to follow recommendations, modeling the real-world value platforms provide to subscribers (market intelligence, reduced uncertainty).

### Landlord Reward (Control)

```
landlord_reward = profit / reward_norm
```

---

## Compliance

Compliance is **soft and distance-based**:

```python
compliance_i = max(0, 1 - abs(landlord_action_i - hub_recommendation_i) / 4)
```

- Exact match → 1.0
- Off by 1 action → 0.75
- Off by 2 → 0.50
- Off by 4 (opposite extreme) → 0.0

The **compliance rate** for an episode is the mean compliance score across all landlords and timesteps. High compliance + high prices = evidence of hub-and-spoke collusion. Low compliance = the Hub fails to coordinate, supporting H0.

---

## Two-Level Training Loop

Hub and landlord policies are co-trained via **alternating optimization** (Zheng et al. 2022):

```
for outer_epoch in range(num_outer_epochs):

    # Phase 1: Train landlords (Hub frozen)
    freeze(hub_policy)
    train_ippo(landlords, HubSpokeHousingMarketEnv with frozen hub)

    # Phase 2: Train Hub (landlords frozen)
    freeze(landlord_policies)
    train_ppo(hub, HubTrainingEnv with frozen landlords)

    # Evaluate and check convergence
    evaluate()
    if converged: break
```

Alternating (not simultaneous) because each level needs a stable target to optimize against. Simultaneous training leads to non-stationarity.

**Convergence criteria** (via `ConvergenceChecker`):
- Landlord reward variance < threshold (policies stabilized)
- Compliance rate slope < threshold (not trending)
- Price coefficient of variation < threshold (prices stabilized)

---

## Step Sequence

Each monthly step in `HubSpokeHousingMarketEnv`:

```
1. Build Hub observation (full private data for all N landlords)
2. Hub policy outputs N recommendations
3. Build landlord observations (own state + hub rec as dim 3)
4. Each landlord policy outputs its action independently
5. Apply ACTUAL landlord actions as price multipliers
6. PhysicsEngine.step() runs with actual prices → tenant decisions
7. Compute compliance scores (soft distance)
8. Compute landlord rewards (profit + compliance bonus)
9. Compute Hub reward (compliance-weighted profit)
10. Return observations, rewards, terminated, truncated, infos
```

---

## Attention-Based Hub Feature Extractor

For scalability beyond N=5, the Hub uses `HubAttentionExtractor` — a custom SB3 feature extractor treating the observation as a set of landlord embeddings:

```
Input: flat obs (4*N + 3)
  → Reshape to (N, 4) landlord features + (3,) globals
  → Linear projection to embed_dim per landlord
  → Self-attention across landlords (permutation equivariant)
  → Mean pool → fixed-size embedding regardless of N
  → Concat with globals projection
Output: (embed_dim + 3) features
```

Drop-in swap via SB3 `policy_kwargs`. Benefits: permutation equivariance (landlord identity doesn't matter), relational reasoning via self-attention, and transfer across different N values.

---

## Experimental Protocol

### Training

1. **Control:** Train IPPO agents (independent PPO, no Hub) on `HousingMarketEnv`
2. **Treatment:** Train two-level system (Hub + landlords) via alternating optimization

Both use identical PhysicsEngine and tenant parameters. The only difference is the Hub recommendation mechanism and the information asymmetry it creates.

### Evaluation

Paired evaluation via `run_experiment()`: matched-seed episodes running both Control and Treatment. Outputs landlord-month panel data to DuckDB (`experiment_panel` table).

### Panel Dataset Schema

Unit of analysis = **Landlord-Month** (stored in DuckDB `experiment_panel` table):

| Column | Description |
|--------|-------------|
| `experiment_id` | Experiment identifier |
| `episode_id` | Episode identifier |
| `timestep` | Month within episode |
| `landlord_id` | Landlord identifier |
| `condition` | "control" or "treatment" |
| `price` | Actual listed rent price |
| `hub_recommended_price` | Hub's recommended price (NaN for control) |
| `hub_recommendation_action` | Hub's recommended action index (NaN for control) |
| `landlord_action` | Landlord's chosen action index |
| `complied` | Compliance score 0–1 (NaN for control) |
| `occupancy` | Occupancy rate |
| `revenue` | Monthly revenue |
| `profit` | Monthly profit |
| `vacancy_rate` | Market-wide vacancy |
| `market_mean_price` | Market-wide mean price |
| `moves` | Number of tenant moves this month |
| `expiry_risk` | Fraction of tenants with expiring leases |
| `hub_reward` | Hub's reward this step (NaN for control) |
| `num_landlords` | Number of landlords |
| `seed` | Episode seed |

### Statistical Analysis

Panel analysis is conducted in **R** using the exported DuckDB data. Fixed Effects regression:

```
Price_it = β₀ + β₁·HubAlgorithm_t + γ·X_it + α_i + ε_it
```

A statistically significant positive β₁ provides evidence of algorithmic collusion.

---

## Income Calibration

Tenant income distributions are calibrated from **ACS PUMS** (American Community Survey Public Use Microdata Sample) microdata for renter households. The `city` config parameter (e.g., `"Austin, TX"`) selects the relevant PUMA, and `census_filter` controls the population subset (`"working_age"`, `"labor_force"`, or `"all"`). Log-normal parameters are fit to the empirical distribution.

---

## Key Design Principles

1. **The Hub recommends; landlords decide.** The Hub cannot force prices — it can only suggest. Whether landlords follow is emergent learned behavior.

2. **Information asymmetry as the treatment variable.** Treatment landlords receive the Hub's recommendation but lose market statistics (4D obs). Control landlords see market stats but no recommendation (5D obs). Same physics, same action space, same reward structure. This ensures β₁ captures the causal effect of the Hub mechanism.

3. **Compliance is the key signal.** High prices alone don't prove collusion. The smoking gun is high prices *plus* high compliance — landlords following Hub recommendations that are collectively supra-competitive.

4. **Alternating optimization for stability.** Co-training simultaneously leads to non-stationary environments. Alternating freezing (Zheng et al. 2022) gives each level a stable target.

5. **Statistical rigor.** Paired episodes with Fixed Effects regression, not eyeballing one trajectory.

---

## File Structure

```
src/
  physics/
    engine.py              — Vectorized NumPy tenant simulation core
    constants.py           — Tenant state matrix columns: INCOME, CURRENT_RENT,
                             LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST
  environment/
    _base.py               — HousingEnvCore mixin (shared state, obs building, physics)
    housing_env.py         — PettingZoo ParallelEnv for IPPO (Control)
    hub_spoke_env.py       — Two-level PettingZoo env (Hub as external policy)
    hub_training_env.py    — Gymnasium wrapper for Hub training (frozen landlords)
  agents/
    base.py                — BaseAgent, OccupancyRuleAgent, RandomAgent
    rl_agent.py            — SB3 PPO wrapper for trained landlord policies
    hub_agent.py           — Hub PPO wrapper with recommend() interface
    hub_attention.py       — HubAttentionExtractor (self-attention feature extractor)
  analysis/
    metrics.py             — HHI, Lerner Index, markup, rent burden, compliance rate,
                             price premium, consumer surplus
    plots.py               — Price/occupancy trajectories, burden distributions,
                             training metrics, Control vs Treatment overlays, sweep facets
    report.py              — Summary generation from DuckDB or CSV
  config.py                — SimulationConfig / TrainingConfig dataclasses
  training.py              — train_ippo(), train_hub(), train_two_level(); freeze/thaw
  orchestrator.py          — run_single(): Control → Treatment → Paired Eval → Plots
  sweep.py                 — Parameter grid sweep with Ctrl+C checkpointing
  evaluation.py            — Paired Control/Treatment evaluation, DuckDB panel export
  convergence.py           — ConvergenceChecker for alternating optimization
  distributions.py         — BatchedMultiCategorical for hub MultiDiscrete actions
  dashboard.py             — Rich-based live terminal dashboard
  model_zoo.py             — Pretrained weights at models/zoo/ for warm-starting
  census.py                — ACS PUMS income pipeline for calibrated tenant incomes
  db.py                    — DuckDB storage (experiment_panel, summary_stats, etc.)

scripts/
  simulate.py              — Main entry point: edit CONFIG dict, run full pipeline
  eval.py                  — Re-evaluate trained models on different parameters

tests/                     — ~190 tests across 8 test files
```

---

## Open Questions

1. **Compliance incentive balance:** The `compliance_bonus` parameter tunes how much landlords are rewarded for following recommendations vs. pure profit. Too high → trivial compliance; too low → landlords ignore the Hub. Requires empirical tuning.

2. **Compute budget:** Two-level training is ~2× the compute of standard IPPO per outer epoch. Total training time scales with `outer_epochs × (landlord_steps + hub_steps)`.
