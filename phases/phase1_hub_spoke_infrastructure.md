# Phase 1: Hub-and-Spoke Environment & Agents

## Goal
Build the two-level MARL infrastructure: the Hub-and-Spoke environment, Hub agent, and Hub training wrapper. This is the foundation for the entire treatment group.

## Prerequisites
- Existing `HousingMarketEnv` (complete)
- Existing `PhysicsEngine` (complete)
- Existing `BaseAgent` / `RLAgent` (complete)

---

## Tasks

### 1.1 Implement `HubSpokeHousingMarketEnv`
**File:** `src/environment/hub_spoke_env.py`
**Effort:** Large
**Dependencies:** None

A PettingZoo `ParallelEnv` that wraps the same `PhysicsEngine` but adds the Hub as an external policy called internally during `step()`.

**Key design decisions (from design doc):**
- Hub is an **external policy** passed at construction (`hub_policy=None` for no-Hub fallback)
- PettingZoo agents are **only the landlords** — the Hub acts inside `step()` before landlord obs are built
- Landlord obs space: **Box(6,)** — original 5 dims + hub recommendation normalized to [0,1]
- When `hub_policy is None`, dim 5 defaults to 0.5 (Hold recommendation)

**Step sequence per month:**
1. Build Hub observation (full private data: occupancy, price, expiry_risk, revenue per landlord + 3 market globals)
2. Hub policy outputs N recommendations (one `Discrete(5)` per landlord)
3. Build landlord observations (own data + hub rec injected as dim 5)
4. Each landlord policy outputs its action independently
5. Apply **actual landlord actions** as price multipliers (NOT Hub recs)
6. `PhysicsEngine.step()` runs with actual prices
7. Compute landlord rewards (own profit, identical to Control)
8. Compute Hub reward (Σ profit_i × compliance_i / reward_norm)
9. Record compliance flags in `infos` dict
10. Return (obs, rewards, terminated, truncated, infos)

**Hub observation space:**
```
Box(4*N + 3):
  Per-landlord (4 dims × N): [occupancy_i, price_norm_i, expiry_risk_i, revenue_norm_i]
  Market globals (3 dims): [market_vacancy, mean_price_norm, total_revenue_norm]
```

**Hub action space:**
```
MultiDiscrete([5] * N)  — one recommendation per landlord
```

**Infos dict (per landlord):**
- `hub_recommendation`: int (0-4)
- `complied`: bool
- `recommended_price`: float (dollar amount the Hub rec maps to)

**Implementation notes:**
- Reuse `PhysicsEngine` identically — same tenant sim, same parameters
- Cache `reward_norm` at init (it's constant per episode)
- Compute `market_mean_norm` once per step (not per-agent)
- Store `_last_hub_recommendations` for the infos dict

---

### 1.2 Implement `HubTrainingEnv`
**File:** `src/environment/hub_training_env.py`
**Effort:** Medium
**Dependencies:** #1.1

A **Gymnasium** (single-agent) env wrapper that exposes the Hub's interface for PPO training. Internally runs frozen landlord policies.

**Design:**
```python
class HubTrainingEnv(gymnasium.Env):
    observation_space = Box(4*N + 3)
    action_space = MultiDiscrete([5]*N)
```

**Step logic:**
1. Receive `hub_action` (N recommendations)
2. Build landlord observations (including the recommendations)
3. Run frozen landlord policies to get their actions
4. Apply landlord actions to PhysicsEngine
5. Compute `hub_reward = Σ(profit_i × compliance_i) / reward_norm`
6. Return (hub_obs, hub_reward, terminated, truncated, info)

**Constructor params:**
- `config: SimulationConfig`
- `frozen_landlord_policies`: callable(agent_name, obs) → action, or a shared SB3 model
- `hub_reward_variant`: enum for reward function selection (linear, power-law, compliance-bonus)

**Notes:**
- This env wraps a `HubSpokeHousingMarketEnv` internally
- Frozen landlord policies must be deterministic during Hub training
- Episode length = `config.num_steps` (120 months)

---

### 1.3 Implement `HubAgent`
**File:** `src/agents/hub_agent.py`
**Effort:** Small
**Dependencies:** None

Wrapper class for the Hub's trained PPO policy, analogous to `RLAgent`.

**Interface:**
```python
class HubAgent:
    def __init__(self, model_path: str, num_landlords: int):
        ...
    def recommend(self, hub_obs: np.ndarray) -> np.ndarray:
        """Return array of N recommended actions (shape: (N,))."""
        ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str, num_landlords: int) -> "HubAgent": ...
```

**Notes:**
- Uses SB3 `PPO.load()` / `PPO.predict()` under the hood
- `deterministic=True` for evaluation, `deterministic=False` during training
- Include a `RandomHubAgent` subclass for baseline comparison (random recommendations)

---

### 1.4 Extend `EconTelemetryCallback` for Hub Metrics
**File:** `src/callbacks.py` (modify)
**Effort:** Small
**Dependencies:** #1.1

Add Hub-specific TensorBoard logging:
- `hub/compliance_rate`: fraction of (landlord, step) pairs where landlord followed recommendation
- `hub/hub_reward`: Hub's total reward per episode
- `hub/rec_distribution`: histogram of recommendations (how often each action is recommended)
- `hub/mean_price_premium`: Treatment mean price vs expected competitive price
- `hub/defection_rate`: 1 - compliance_rate

---

### 1.5 Update `SimulationConfig` for Hub Parameters
**File:** `src/config.py` (modify)
**Effort:** Small
**Dependencies:** None

Add Hub-related config fields:
- `hub_reward_variant: str = "linear"` — which reward function ("linear", "power_law", "compliance_bonus")
- `hub_reward_alpha: float = 1.5` — exponent for power-law variant
- `hub_compliance_threshold: float = 0.5` — threshold for compliance bonus variant
- `hub_compliance_beta: float = 0.5` — bonus magnitude for compliance bonus variant

Update `add_simulation_args()` and `sim_config_from_args()` accordingly.

---

### 1.6 Write Tests
**File:** `tests/test_hub_spoke_env.py`, `tests/test_hub_training_env.py`, `tests/test_hub_agent.py`
**Effort:** Medium
**Dependencies:** #1.1, #1.2, #1.3

**Test cases for HubSpokeHousingMarketEnv:**
- Env initializes with correct agent names (landlord_0..N)
- Observation space is Box(6,) for each landlord
- Hub recommendation appears in landlord obs dim 5
- Without hub_policy, dim 5 defaults to 0.5
- Compliance is correctly computed (action == recommendation)
- Hub reward is zero when all landlords defect
- Hub reward equals sum of profits when all comply
- PhysicsEngine state is identical to HousingMarketEnv given same actions
- Infos dict contains hub_recommendation, complied, recommended_price

**Test cases for HubTrainingEnv:**
- Observation space is Box(4*N + 3)
- Action space is MultiDiscrete([5]*N)
- Frozen landlord policies are called correctly
- Hub reward computation matches manual calculation
- Episode terminates at num_steps

**Test cases for HubAgent:**
- recommend() returns array of shape (N,)
- Actions are in range [0, 4]
- Save/load round-trip preserves behavior
- RandomHubAgent produces uniform distribution

---

## Acceptance Criteria
- [ ] `HubSpokeHousingMarketEnv` passes all tests and produces valid market dynamics
- [ ] `HubTrainingEnv` can train a Hub PPO policy for at least 1k steps without error
- [ ] `HubAgent` can load a trained model and produce recommendations
- [ ] Compliance tracking works correctly (verified by test with deterministic agents)
- [ ] TensorBoard shows Hub metrics when using the new env
- [ ] All existing tests still pass (no regressions)

## Estimated Effort
~3-5 days of focused implementation + testing
