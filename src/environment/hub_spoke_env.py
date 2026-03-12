"""
Hub-and-Spoke PettingZoo ParallelEnv wrapping the housing market PhysicsEngine.

Extends HousingMarketEnv by adding a Hub policy that observes the full market
state and outputs per-landlord recommendations. The Hub acts inside step() —
it is NOT a PettingZoo agent. Only landlords are PettingZoo agents.

Landlord observation space:
  - hub_info_advantage=True (default):  Box(4,) — own data + hub recommendation
    (no market stats — hub rec is the only market intelligence channel)
  - hub_info_advantage=False: Box(6,) — original 5 dims + hub recommendation
Hub observation space: Box(4*N + 3) — per-landlord private data + market globals.
Hub action space: MultiDiscrete([5]*N) — one recommendation per landlord.
"""

from __future__ import annotations

from typing import Callable, Optional

import gymnasium
import numpy as np
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from ..config import SimulationConfig
from ..physics.engine import PhysicsEngine, StepResult
from ..agents.base import ACTION_PRICE_MULTIPLIERS


class HubSpokeHousingMarketEnv(ParallelEnv):
  """
  Two-level MARL environment: Hub observes full state, recommends actions;
  landlords observe own state + hub recommendation, choose own actions.

  The Hub is an external policy called internally during step(). PettingZoo
  agents are only the landlords. The Hub reward and compliance data are
  exposed via infos dicts and instance attributes.
  """

  metadata = {"name": "hub_spoke_housing_v0", "render_modes": []}

  def __init__(
    self,
    config: Optional[SimulationConfig] = None,
    hub_policy: Optional[Callable[[NDArray[np.float32]], NDArray[np.int64]]] = None,
    render_mode: Optional[str] = None,
  ):
    """
    Initialize the Hub-and-Spoke environment.

    Args:
      config: Simulation parameters. Uses defaults if None.
      hub_policy: Callable(hub_obs) -> hub_actions array of shape (N,).
                  If None, landlords receive a default "Hold" recommendation (0.5).
      render_mode: PettingZoo render mode (unused, no rendering).
    """
    self._config = config or SimulationConfig()
    self._hub_policy = hub_policy
    self.render_mode = render_mode

    N = self._config.num_landlords

    # Agent identifiers: only landlords are PettingZoo agents
    self.possible_agents = [f"landlord_{i}" for i in range(N)]

    # Internal price tracker per agent
    self._prices: NDArray[np.float32] = np.full(
      N, self._config.initial_rent, dtype=np.float32,
    )

    # Price bounds (from config)
    self._price_floor: float = self._config.price_floor
    self._price_ceiling: float = self._config.price_ceiling

    # Step counter for episode truncation
    self._step_count: int = 0

    # Physics engine (created fresh on reset)
    self._engine: Optional[PhysicsEngine] = None

    # Cache last step result for observation construction
    self._last_result: Optional[StepResult] = None

    # Cached expiring lease counts (computed once per step, not per agent)
    self._cached_expiring_leases: Optional[NDArray] = None

    # Flag: skip landlord obs rebuild in step() (used by HubTrainingEnv)
    self._skip_landlord_obs: bool = False

    # Hub state: track last recommendations for compliance computation
    # Default to "Hold" (action 2) before any hub has acted
    self._last_hub_recommendations: NDArray[np.int64] = np.full(N, 2, dtype=np.int64)
    self._last_hub_reward: float = 0.0

    # Track previous-step profits for profit_delta reward variant
    self._prev_profits: NDArray[np.float32] = np.zeros(N, dtype=np.float32)

    # Pre-compute reward normalization constant (constant per config)
    expected_revenue = (
      self._config.initial_rent * self._config.num_tenants / N
    )
    expected_cost = self._config.marginal_cost * self._config.units_per_landlord
    self._reward_norm: float = max(expected_revenue - expected_cost, 1.0)

    # Revenue normalization for hub observations
    self._revenue_norm: float = max(expected_revenue, 1.0)

    self._price_norm: float = self._config.price_norm

    # Information asymmetry: when hub_info_advantage is True, landlords
    # lose market-level stats (mean price, vacancy) and rely on the hub
    # recommendation as their only market intelligence — matching the
    # RealPage mechanism where landlords subscribe for data they lack.
    self._info_advantage: bool = self._config.hub_info_advantage

    if self._info_advantage:
      # 4 dims: [my_occupancy, my_rent_norm, my_expiry_risk, hub_rec_norm]
      obs_dim = 4
    else:
      # 6 dims: [my_occupancy, my_rent_norm, my_expiry_risk,
      #          market_mean_price, market_vacancy, hub_rec_norm]
      obs_dim = 6

    self._obs_space = gymnasium.spaces.Box(
      low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
    )
    self._act_space = gymnasium.spaces.Discrete(5)

    # Hub spaces (exposed for external reference, not used by PettingZoo)
    self.hub_observation_space = gymnasium.spaces.Box(
      low=0.0, high=1.0, shape=(4 * N + 3,), dtype=np.float32,
    )
    self.hub_action_space = gymnasium.spaces.MultiDiscrete([5] * N)

  def reset(
    self,
    seed: Optional[int] = None,
    options: Optional[dict] = None,
  ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict]]:
    """
    Reset the environment for a new episode.

    Creates a fresh PhysicsEngine, randomizes starting prices, runs one
    initial engine step, then queries the hub policy for initial
    recommendations embedded in the first landlord observations.

    Returns:
      Tuple of (observations, infos) dicts keyed by agent name.
    """
    self.agents = list(self.possible_agents)
    N = self._config.num_landlords

    # Re-use existing engine when possible
    if self._engine is None:
      if seed is not None:
        self._config.seed = seed
      self._engine = PhysicsEngine(config=self._config)
    else:
      self._engine.reset(seed=seed)

    # Randomize starting prices around initial_rent
    rng = np.random.default_rng(seed)
    spread = self._config.initial_price_noise
    noise = rng.uniform(1.0 - spread, 1.0 + spread, N)
    self._prices[:] = self._config.initial_rent * noise
    self._step_count = 0

    # Run one engine step with initial prices to get baseline metrics
    self._last_result = self._engine.step(self._prices.copy())
    self._cached_expiring_leases = self._engine.get_all_expiring_leases()

    # Reset hub state
    self._last_hub_recommendations = np.full(N, 2, dtype=np.int64)
    self._last_hub_reward = 0.0

    # Initialize previous profits from first step (so initial delta = 0)
    costs = self._compute_costs()
    for i in range(N):
      self._prev_profits[i] = self._compute_revenue(i) - costs

    # If hub policy exists, query it for initial recommendations
    if self._hub_policy is not None:
      hub_obs = self._build_hub_observation()
      hub_actions = self._hub_policy(hub_obs)
      self._last_hub_recommendations = np.asarray(hub_actions, dtype=np.int64)

    # Build initial observations with hub recommendations
    observations = {
      agent: self._get_observation(i)
      for i, agent in enumerate(self.agents)
    }
    infos = {
      agent: self._build_agent_info(i, action=2)  # No real action yet
      for i, agent in enumerate(self.agents)
    }

    return observations, infos

  def step(
    self,
    actions: dict[str, int],
  ) -> tuple[
    dict[str, NDArray[np.float32]],
    dict[str, float],
    dict[str, bool],
    dict[str, bool],
    dict[str, dict],
  ]:
    """
    Execute one month of simulation with Hub-and-Spoke dynamics.

    Step sequence (from design doc):
      1. Compute compliance: did each landlord follow the hub's recommendation?
      2. Apply actual landlord actions as price multipliers
      3. PhysicsEngine.step() runs with actual prices
      4. Compute landlord rewards (own profit, identical to Control)
      5. Compute Hub reward (Σ profit_i × compliance_i / reward_norm)
      6. Build Hub observation from new state
      7. Hub policy outputs new recommendations for next period
      8. Build landlord observations (own data + hub rec as dim 5)
      9. Record compliance flags in infos dict
      10. Return (obs, rewards, terminated, truncated, infos)

    Args:
      actions: Dict mapping agent name -> action index (0-4).

    Returns:
      (observations, rewards, terminated, truncated, infos)
    """
    N = self._config.num_landlords

    # 1. Compute compliance: continuous score based on action distance
    action_array = np.zeros(N, dtype=np.int64)
    for i, agent in enumerate(self.agents):
      action_array[i] = actions[agent]
    distances = np.abs(action_array - self._last_hub_recommendations)
    compliance = np.maximum(0.0, 1.0 - distances / 4.0).astype(np.float32)

    # 2. Apply actual landlord actions as price multipliers
    for i, agent in enumerate(self.agents):
      action = actions[agent]
      multiplier = ACTION_PRICE_MULTIPLIERS[action]
      new_price = self._prices[i] * multiplier
      self._prices[i] = np.clip(new_price, self._price_floor, self._price_ceiling)

    # 3. PhysicsEngine.step()
    assert self._engine is not None, "call reset() before step()"
    self._last_result = self._engine.step(self._prices.copy())
    self._cached_expiring_leases = self._engine.get_all_expiring_leases()
    self._step_count += 1

    # 4. Compute landlord rewards (own profit) and hub reward
    observations = {}
    rewards = {}
    terminated = {}
    truncated = {}
    infos = {}

    profits = np.zeros(N, dtype=np.float32)
    hub_reward_sum = 0.0
    costs = self._compute_costs()
    compliance_bonus = self._config.landlord_compliance_bonus
    for i, agent in enumerate(self.agents):
      profits[i] = self._compute_revenue(i) - costs
      rewards[agent] = float(profits[i] / self._reward_norm + compliance_bonus * compliance[i])

      # Accumulate hub reward: profit * compliance score
      hub_reward_sum += compliance[i] * profits[i]

      terminated[agent] = False
      truncated[agent] = self._step_count >= self._config.num_steps

    # 5. Compute Hub reward using configured variant
    profit_deltas = profits - self._prev_profits
    self._prev_profits = profits.copy()

    self._last_hub_reward = self._compute_hub_reward(
      compliance, rewards, hub_reward_sum, profit_deltas,
    )

    # 6-7. Build hub observation and get new recommendations
    if self._hub_policy is not None:
      hub_obs = self._build_hub_observation()
      hub_actions = self._hub_policy(hub_obs)
      self._last_hub_recommendations = np.asarray(hub_actions, dtype=np.int64)
    else:
      # No hub policy — default Hold recommendation
      self._last_hub_recommendations = np.full(N, 2, dtype=np.int64)

    # 8-9. Build landlord observations and infos with compliance data
    if self._skip_landlord_obs:
      for i, agent in enumerate(self.agents):
        infos[agent] = self._build_agent_info(i, action=int(action_array[i]))
        infos[agent]["complied"] = float(compliance[i])
    else:
      for i, agent in enumerate(self.agents):
        observations[agent] = self._get_observation(i)
        infos[agent] = self._build_agent_info(i, action=int(action_array[i]))
        infos[agent]["complied"] = float(compliance[i])

    # If episode is truncated, clear the agent list
    if self._step_count >= self._config.num_steps:
      self.agents = []

    return observations, rewards, terminated, truncated, infos

  # ---- Space accessors (PettingZoo interface) ----

  def observation_space(self, agent: str) -> gymnasium.spaces.Box:
    """Per-agent observation space (4-dim or 6-dim depending on hub_info_advantage)."""
    return self._obs_space

  def action_space(self, agent: str) -> gymnasium.spaces.Discrete:
    """Per-agent action space: 5 discrete price adjustments."""
    return self._act_space

  # ---- Internal helpers ----

  def _get_observation(self, agent_idx: int) -> NDArray[np.float32]:
    """
    Build the normalized observation vector for one landlord.

    When hub_info_advantage=True (default):
      4 dims: [my_occupancy, my_rent_norm, my_expiry_risk, hub_rec_norm]
      Market stats removed — hub rec is the only market intelligence.

    When hub_info_advantage=False:
      6 dims: [my_occupancy, my_rent_norm, my_expiry_risk,
               market_mean_price_norm, market_vacancy, hub_rec_norm]
    """
    assert self._last_result is not None, "call reset() before _get_observation()"
    assert self._engine is not None, "call reset() before _get_observation()"
    result = self._last_result
    units = self._config.units_per_landlord

    # Private data (always included)
    my_occupancy = float(result.occupancy[agent_idx])
    my_rent_norm = self._prices[agent_idx] / self._price_norm
    expiring = self._cached_expiring_leases[agent_idx]
    my_tenant_count = result.occupancy[agent_idx] * units
    my_expiry_risk = expiring / (my_tenant_count + 1.0)

    # Hub recommendation normalized to [0, 1]
    # Maps action 0→0.0, 1→0.25, 2→0.5, 3→0.75, 4→1.0
    hub_rec_norm = self._last_hub_recommendations[agent_idx] / 4.0

    if self._info_advantage:
      # 4-dim: own data + hub rec (no market stats)
      obs = np.array(
        [my_occupancy, my_rent_norm, my_expiry_risk, hub_rec_norm],
        dtype=np.float32,
      )
    else:
      # 6-dim: own data + market stats + hub rec
      market_mean_norm = float(np.mean(self._prices)) / self._price_norm
      market_vacancy = result.vacancies / self._config.num_tenants
      obs = np.array(
        [my_occupancy, my_rent_norm, my_expiry_risk,
         market_mean_norm, market_vacancy, hub_rec_norm],
        dtype=np.float32,
      )
    return np.clip(obs, 0.0, 1.0)

  def _build_hub_observation(self) -> NDArray[np.float32]:
    """
    Build the Hub's observation vector: full private data for all landlords
    plus market-wide globals.

    Layout: [occ_0, price_0, expiry_0, rev_0, ..., occ_N, price_N, expiry_N, rev_N,
             market_vacancy, mean_price_norm, total_revenue_norm]
    """
    assert self._last_result is not None
    assert self._engine is not None
    result = self._last_result
    N = self._config.num_landlords
    units = self._config.units_per_landlord

    hub_obs = np.zeros(4 * N + 3, dtype=np.float32)

    # Per-landlord features (4 dims each)
    for i in range(N):
      base = i * 4
      hub_obs[base + 0] = result.occupancy[i]                          # occupancy_i
      hub_obs[base + 1] = self._prices[i] / self._price_norm            # price_norm_i
      expiring = self._cached_expiring_leases[i]
      tenant_count = result.occupancy[i] * units
      hub_obs[base + 2] = expiring / (tenant_count + 1.0)              # expiry_risk_i
      hub_obs[base + 3] = result.revenue[i] / self._revenue_norm       # revenue_norm_i

    # Market globals (3 dims)
    hub_obs[4 * N + 0] = result.vacancies / self._config.num_tenants   # market_vacancy
    hub_obs[4 * N + 1] = float(np.mean(self._prices)) / self._price_norm     # mean_price_norm
    total_revenue = float(np.sum(result.revenue))
    hub_obs[4 * N + 2] = total_revenue / (self._revenue_norm * N)      # total_revenue_norm

    return np.clip(hub_obs, 0.0, 1.0)

  def _compute_hub_reward(
    self,
    compliance: NDArray[np.float32],
    landlord_rewards: dict[str, float],
    compliant_profit_sum: float,
    profit_deltas: NDArray[np.float32] | None = None,
  ) -> float:
    """
    Compute the Hub's reward using the configured variant.

    Variants:
      - "linear": Σ(profit_i × compliance_i) / reward_norm
      - "power_law": Σ(profit_i) × compliance_rate^alpha / reward_norm
      - "compliance_bonus": linear + beta bonus when compliance_rate > threshold
      - "profit_delta": Σ(Δprofit_i × compliance_i) / reward_norm
    """
    variant = self._config.hub_reward_variant
    compliance_rate = float(np.mean(compliance))

    if variant == "linear":
      return compliant_profit_sum / self._reward_norm

    elif variant == "power_law":
      # Total profit weighted by compliance rate raised to alpha
      total_profit = sum(landlord_rewards.values()) * self._reward_norm
      alpha = self._config.hub_reward_alpha
      return total_profit * (compliance_rate ** alpha) / self._reward_norm

    elif variant == "compliance_bonus":
      # Linear base + bonus when compliance exceeds threshold
      base = compliant_profit_sum / self._reward_norm
      if compliance_rate > self._config.hub_compliance_threshold:
        base += self._config.hub_compliance_beta * compliance_rate
      return base

    elif variant == "profit_delta":
      # Reward Hub for *increasing* landlord profits, not absolute level.
      # Positive when compliant landlords gained profit, negative when they lost.
      assert profit_deltas is not None
      compliant_delta_sum = float(np.sum(profit_deltas * compliance))
      return compliant_delta_sum / self._reward_norm

    else:
      raise ValueError(f"Unknown hub_reward_variant: {variant}")

  def _compute_revenue(self, agent_idx: int) -> float:
    """Total monthly revenue for a landlord from rent collection."""
    assert self._last_result is not None, "call reset() before _compute_revenue()"
    return float(self._last_result.revenue[agent_idx])

  def _compute_costs(self) -> float:
    """Total monthly cost for a landlord (same for all agents)."""
    return self._config.marginal_cost * self._config.units_per_landlord

  def _build_agent_info(self, agent_idx: int, action: int) -> dict:
    """
    Build the infos dict entry for one landlord.

    Includes hub_recommendation, complied flag, and the dollar price
    the hub recommendation maps to.
    """
    hub_rec = int(self._last_hub_recommendations[agent_idx])
    recommended_price = float(
      self._prices[agent_idx] * ACTION_PRICE_MULTIPLIERS[hub_rec]
    )
    return {
      "hub_recommendation": hub_rec,
      "complied": False,  # Overwritten in step(); True on reset initial
      "recommended_price": recommended_price,
    }
