"""
PettingZoo ParallelEnv wrapping the housing market PhysicsEngine.

Each landlord is an agent that sets discrete pricing actions. The engine
simulates tenant decisions, and agents receive profit-based rewards.

Observation space: Box(5,) with normalized features per agent.
Action space: Discrete(5) matching BaseAgent ACTION_PRICE_MULTIPLIERS.
"""

from __future__ import annotations

from typing import Optional

import gymnasium
import numpy as np
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from ..config import SimulationConfig
from ..physics.engine import PhysicsEngine, StepResult
from ..agents.base import ACTION_PRICE_MULTIPLIERS


class HousingMarketEnv(ParallelEnv):
  """
  Multi-agent housing market environment for IPPO training.

  Wraps a PhysicsEngine instance so each landlord is a PettingZoo agent.
  One step = one month of simulation. Episodes last config.num_steps months.
  """

  metadata = {"name": "housing_market_v0", "render_modes": []}

  def __init__(
    self,
    config: Optional[SimulationConfig] = None,
    render_mode: Optional[str] = None,
  ):
    """
    Initialize the environment.

    Args:
      config: Simulation parameters. Uses defaults if None.
      render_mode: PettingZoo render mode (unused, no rendering).
    """
    self._config = config or SimulationConfig()
    self.render_mode = render_mode

    # Agent identifiers: ["landlord_0", "landlord_1", ..., "landlord_N"]
    self.possible_agents = [
      f"landlord_{i}" for i in range(self._config.num_landlords)
    ]

    # Internal price tracker per agent (mirrors BaseAgent._price logic)
    self._prices: NDArray[np.float32] = np.full(
      self._config.num_landlords,
      self._config.initial_rent,
      dtype=np.float32,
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

    # Pre-compute reward normalization constant (constant per config)
    expected_revenue = (
      self._config.initial_rent
      * self._config.num_tenants
      / self._config.num_landlords
    )
    expected_cost = self._config.marginal_cost * self._config.units_per_landlord
    self._reward_norm: float = max(expected_revenue - expected_cost, 1.0)

    self._price_norm: float = self._config.price_norm

    # Pre-build spaces (one per agent, but all identical).
    # Stored as instance attributes instead of @lru_cache to keep
    # the method signatures compatible with ParallelEnv.
    self._obs_space = gymnasium.spaces.Box(
      low=0.0, high=1.0, shape=(5,), dtype=np.float32,
    )
    self._act_space = gymnasium.spaces.Discrete(5)

  def reset(
    self,
    seed: Optional[int] = None,
    options: Optional[dict] = None,
  ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict]]:
    """
    Reset the environment for a new episode.

    Creates a fresh PhysicsEngine, resets all prices, and runs one
    initial step to get baseline metrics for the first observation.

    Returns:
      Tuple of (observations, infos) dicts keyed by agent name.
    """
    # Active agents for this episode
    self.agents = list(self.possible_agents)

    # Re-use existing engine when possible (avoids re-allocating buffers).
    # Pass seed directly to engine.reset() instead of mutating shared config.
    if self._engine is None:
      if seed is not None:
        self._config.seed = seed
      self._engine = PhysicsEngine(config=self._config)
    else:
      self._engine.reset(seed=seed)

    # Randomize starting prices around initial_rent to create
    # immediate price dispersion so tenants have a reason to move.
    rng = np.random.default_rng(seed)
    spread = self._config.initial_price_noise
    noise = rng.uniform(1.0 - spread, 1.0 + spread, self._config.num_landlords)
    self._prices[:] = self._config.initial_rent * noise
    self._step_count = 0

    # Run one engine step with initial prices to get baseline metrics
    self._last_result = self._engine.step(self._prices.copy())
    self._cached_expiring_leases = self._engine.get_all_expiring_leases()

    # Build initial observations
    observations = {
      agent: self._get_observation(i)
      for i, agent in enumerate(self.agents)
    }
    infos = {agent: {} for agent in self.agents}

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
    Execute one month of simulation.

    1. Apply price multipliers to internal prices
    2. Run engine.step() with updated prices
    3. Compute observations and rewards for each agent
    4. Check truncation (episode length limit)

    Args:
      actions: Dict mapping agent name -> action index (0-4).

    Returns:
      (observations, rewards, terminated, truncated, infos)
    """
    # 1. Apply price multipliers (same logic as BaseAgent.apply_action)
    # REVIEW(perf): Python loop with per-scalar np.clip — vectorize with:
    #   action_arr = np.array([actions[a] for a in self.agents])
    #   mults = np.array([ACTION_PRICE_MULTIPLIERS[a] for a in action_arr])
    #   self._prices = np.clip(self._prices * mults, self._price_floor, self._price_ceiling)
    for i, agent in enumerate(self.agents):
      action = actions[agent]
      multiplier = ACTION_PRICE_MULTIPLIERS[action]
      new_price = self._prices[i] * multiplier
      self._prices[i] = np.clip(new_price, self._price_floor, self._price_ceiling)

    # 2. Run physics engine step
    assert self._engine is not None, "call reset() before step()"
    self._last_result = self._engine.step(self._prices.copy())
    self._cached_expiring_leases = self._engine.get_all_expiring_leases()
    self._step_count += 1

    # 3. Compute observations and rewards
    observations = {}
    rewards = {}
    terminated = {}
    truncated = {}
    infos = {}

    for i, agent in enumerate(self.agents):
      observations[agent] = self._get_observation(i)

      profit = self._compute_revenue(i) - self._compute_costs(i)
      rewards[agent] = float(profit / self._reward_norm)
      

      # No early termination
      terminated[agent] = False

      # Truncate at episode length limit
      truncated[agent] = self._step_count >= self._config.num_steps

      infos[agent] = {
          "mean_price": float(np.mean(self._prices)),
          "vacancy_rate": float(self._last_result.vacancies / self._config.num_tenants),
      }

    # If episode is truncated, clear the agent list
    if self._step_count >= self._config.num_steps:
      self.agents = []

    return observations, rewards, terminated, truncated, infos

  def observation_space(self, agent: str) -> gymnasium.spaces.Box:
    """
    Per-agent observation space: 5-dimensional normalized features.

    Dims: [my_occupancy, my_avg_rent_norm, my_expiry_risk,
           market_mean_price_norm, market_vacancy]
    """
    return self._obs_space

  def action_space(self, agent: str) -> gymnasium.spaces.Discrete:
    """
    Per-agent action space: 5 discrete price adjustments.

    0=Panic Cut(-5%), 1=Small Cut(-1%), 2=Hold, 3=Small Hike(+1%), 4=Aggressive Hike(+5%)
    """
    return self._act_space

  def _compute_costs(self, agent_idx: int) -> float:
    """
    Total monthly cost for a landlord. Carrying costs are charged on ALL
    units (mortgage, maintenance, taxes), not just occupied ones.

    Args:
      agent_idx: Integer index of the landlord.

    Returns:
      Total cost in dollars for this month.
    """
    # REVIEW(zen): agent_idx is unused — cost is constant across all agents.
    # Consider caching result in __init__ instead of calling units_per_landlord (ceil()) each time.
    return self._config.marginal_cost * self._config.units_per_landlord

  def _compute_revenue(self, agent_idx: int) -> float:
    """
    Total monthly revenue for a landlord from rent collection.

    Args:
      agent_idx: Integer index of the landlord.

    Returns:
      Total revenue in dollars for this month.
    """
    assert self._last_result is not None, "call reset() before _compute_revenue()"
    return float(self._last_result.revenue[agent_idx])

  def _get_observation(self, agent_idx: int) -> NDArray[np.float32]:
    """
    Build the 5-dim normalized observation vector for one agent.

    Args:
      agent_idx: Integer index of the agent (0-based).

    Returns:
      Float32 array of shape (5,) with values clipped to [0, 1].
    """
    assert self._last_result is not None, "call reset() before _get_observation()"
    assert self._engine is not None, "call reset() before _get_observation()"
    result = self._last_result
    num_tenants = self._config.num_tenants
    units = self._config.units_per_landlord

    # Dim 0: my_occupancy — utilization rate (0-1, 1=full building)
    # occupancy is already tenants/units_per_landlord from the engine
    my_occupancy = float(result.occupancy[agent_idx])

    # Dim 1: my_avg_rent_norm — current price / (2 * initial_rent)
    my_rent_norm = self._prices[agent_idx] / self._price_norm

    # Dim 2: my_expiry_risk — fraction of my tenants with expiring leases
    expiring = self._cached_expiring_leases[agent_idx]
    my_tenant_count = result.occupancy[agent_idx] * units
    # Add 1 to denominator to avoid division by zero
    my_expiry_risk = expiring / (my_tenant_count + 1.0)

    # REVIEW(perf): np.mean(self._prices) is identical for all agents — compute once outside loop.
    # Dim 3: market_mean_price_norm — mean of all prices / (2 * initial_rent)
    market_mean_norm = float(np.mean(self._prices)) / self._price_norm

    # Dim 4: market_vacancy — fraction of tenants with no landlord
    market_vacancy = result.vacancies / num_tenants

    obs = np.array(
      [my_occupancy, my_rent_norm, my_expiry_risk, market_mean_norm, market_vacancy],
      dtype=np.float32,
    )
    return np.clip(obs, 0.0, 1.0)
