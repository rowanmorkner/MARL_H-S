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
from ._base import HousingEnvCore
from ._utils import log_price_obs


class HubSpokeHousingMarketEnv(HousingEnvCore, ParallelEnv):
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
    self._init_core(config)
    self._hub_policy = hub_policy
    self.render_mode = render_mode

    N = self._config.num_landlords

    self.possible_agents = [f"landlord_{i}" for i in range(N)]

    # Flag: skip landlord obs rebuild in step() (used by HubTrainingEnv)
    self._skip_landlord_obs: bool = False

    # Hub state: track last recommendations for compliance computation
    self._last_hub_recommendations: NDArray[np.int64] = np.full(N, 2, dtype=np.int64)
    self._last_hub_reward: float = 0.0

    # Track previous-step profits for profit_delta reward variant
    self._prev_profits: NDArray[np.float32] = np.zeros(N, dtype=np.float32)

    # Information asymmetry: when hub_info_advantage is True, landlords
    # lose market-level stats (mean price, vacancy) and rely on the hub
    # recommendation as their only market intelligence.
    self._info_advantage: bool = self._config.hub_info_advantage

    if self._info_advantage:
      obs_dim = 4
    else:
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
    self.agents = list(self.possible_agents)
    N = self._config.num_landlords

    self._reset_core(seed)

    # Reset hub state
    self._last_hub_recommendations = np.full(N, 2, dtype=np.int64)
    self._last_hub_reward = 0.0

    # Initialize previous profits from first step (so initial delta = 0)
    costs = self._compute_costs()
    for i in range(N):
      self._prev_profits[i] = self._compute_revenue(i) - costs

    # If hub policy exists, query it for initial recommendations
    if self._hub_policy is not None:
      hub_obs = self._build_hub_obs()
      hub_actions = self._hub_policy(hub_obs)
      self._last_hub_recommendations = np.asarray(hub_actions, dtype=np.int64)

    # Build initial observations with hub recommendations
    observations = {
      agent: self._get_observation(i)
      for i, agent in enumerate(self.agents)
    }
    infos = {
      agent: self._build_agent_info(i, action=2)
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
    N = self._config.num_landlords

    # 1. Compute compliance: binary (exact action match)
    action_array = np.zeros(N, dtype=np.int64)
    for i, agent in enumerate(self.agents):
      action_array[i] = actions[agent]
    compliance = (action_array == self._last_hub_recommendations).astype(np.float32)

    # 2. Apply actual landlord actions as price multipliers
    for i, agent in enumerate(self.agents):
      action = actions[agent]
      new_price = self._prices[i] * self._MULTS[action]
      self._prices[i] = np.clip(new_price, self._price_floor, self._price_ceiling)

    # 3. PhysicsEngine.step()
    self._step_physics()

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

      hub_reward_sum += compliance[i] * profits[i]

      terminated[agent] = False
      truncated[agent] = self._is_truncated

    # 5. Compute Hub reward using configured variant
    profit_deltas = profits - self._prev_profits
    self._prev_profits = profits.copy()

    self._last_hub_reward = self._compute_hub_reward(
      compliance, rewards, hub_reward_sum, profit_deltas,
    )

    # 6-7. Build hub observation and get new recommendations
    if self._hub_policy is not None:
      hub_obs = self._build_hub_obs()
      hub_actions = self._hub_policy(hub_obs)
      self._last_hub_recommendations = np.asarray(hub_actions, dtype=np.int64)
    else:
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

    if self._is_truncated:
      self.agents = []

    return observations, rewards, terminated, truncated, infos

  # ---- Space accessors (PettingZoo interface) ----

  def observation_space(self, agent: str) -> gymnasium.spaces.Box:
    return self._obs_space

  def action_space(self, agent: str) -> gymnasium.spaces.Discrete:
    return self._act_space

  # ---- Internal helpers ----

  def set_frozen_hub_policy(self, policy) -> None:
    """Hot-swap the frozen hub policy without recreating the env."""
    self._hub_policy = policy

  def _get_observation(self, agent_idx: int) -> NDArray[np.float32]:
    """
    Build the normalized observation vector for one landlord.

    When hub_info_advantage=True (default):
      4 dims: [my_occupancy, my_rent_norm, my_expiry_risk, hub_rec_norm]

    When hub_info_advantage=False:
      6 dims: original 5 dims + hub_rec_norm
    """
    # Get the standard 5-dim landlord obs
    base_obs = self._build_landlord_obs(agent_idx)

    # Hub recommendation normalized to [0, 1]
    hub_rec_norm = self._last_hub_recommendations[agent_idx] / 4.0

    if self._info_advantage:
      # 4-dim: private data (first 3 dims) + hub rec (no market stats)
      obs = np.array(
        [base_obs[0], base_obs[1], base_obs[2], hub_rec_norm],
        dtype=np.float32,
      )
    else:
      # 6-dim: all 5 dims + hub rec
      obs = np.array(
        [base_obs[0], base_obs[1], base_obs[2],
         base_obs[3], base_obs[4], hub_rec_norm],
        dtype=np.float32,
      )
    return np.clip(obs, 0.0, 1.0)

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
      - "total_profit": sum(profit_i) / (reward_norm * N) — pure market outcome
      - "linear": sum(profit_i * compliance_i) / reward_norm
      - "power_law": sum(profit_i) * compliance_rate^alpha / reward_norm
      - "compliance_bonus": linear + beta bonus when compliance_rate > threshold
      - "profit_delta": sum(delta_profit_i * compliance_i) / reward_norm
    """
    variant = self._config.hub_reward_variant
    compliance_rate = float(np.mean(compliance))
    N = self._config.num_landlords

    if variant == "total_profit":
      total_profit = sum(
        self._compute_revenue(i) - self._compute_costs()
        for i in range(N)
      )
      return total_profit / (self._reward_norm * N)

    elif variant == "linear":
      return compliant_profit_sum / self._reward_norm

    elif variant == "power_law":
      total_profit = sum(landlord_rewards.values()) * self._reward_norm
      alpha = self._config.hub_reward_alpha
      return total_profit * (compliance_rate ** alpha) / self._reward_norm

    elif variant == "compliance_bonus":
      base = compliant_profit_sum / self._reward_norm
      if compliance_rate > self._config.hub_compliance_threshold:
        base += self._config.hub_compliance_beta * compliance_rate
      return base

    elif variant == "profit_delta":
      assert profit_deltas is not None
      compliant_delta_sum = float(np.sum(profit_deltas * compliance))
      return compliant_delta_sum / self._reward_norm

    else:
      raise ValueError(f"Unknown hub_reward_variant: {variant}")

  def _build_agent_info(self, agent_idx: int, action: int) -> dict:
    """
    Build the infos dict entry for one landlord.

    Includes hub_recommendation, complied flag, and the dollar price
    the hub recommendation maps to.
    """
    hub_rec = int(self._last_hub_recommendations[agent_idx])
    recommended_price = float(
      self._prices[agent_idx] * self._MULTS[hub_rec]
    )
    return {
      "hub_recommendation": hub_rec,
      "complied": False,
      "recommended_price": recommended_price,
    }
