"""
PettingZoo ParallelEnv wrapping the housing market PhysicsEngine.

Each landlord is an agent that sets discrete pricing actions. The engine
simulates tenant decisions, and agents receive profit-based rewards.

Observation space: Box(5,) with normalized features per agent.
Action space: Discrete(5) matching ACTION_PRICE_MULTIPLIERS.
"""

from __future__ import annotations

from typing import Optional

import gymnasium
import numpy as np
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from ..config import SimulationConfig
from ._base import HousingEnvCore


class HousingMarketEnv(HousingEnvCore, ParallelEnv):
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
    self._init_core(config)
    self.render_mode = render_mode

    self.possible_agents = [
      f"landlord_{i}" for i in range(self._config.num_landlords)
    ]

    # Pre-build spaces (one per agent, but all identical). Price-log dims
    # (rent_norm, market_mean_norm) get headroom up to 5.0 — see _OBS_HIGH.
    self._obs_space = gymnasium.spaces.Box(
      low=self._OBS_LOW, high=self._OBS_HIGH, dtype=np.float32,
    )
    self._act_space = gymnasium.spaces.Discrete(5)

  def reset(
    self,
    seed: Optional[int] = None,
    options: Optional[dict] = None,
  ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict]]:
    self.agents = list(self.possible_agents)
    self._reset_core(seed)

    observations = {
      agent: self._build_landlord_obs(i)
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
    # 1. Apply price multipliers (vectorizable but kept as loop for clarity)
    for i, agent in enumerate(self.agents):
      action = actions[agent]
      self._prices[i] = self._prices[i] * self._MULTS[action]

    # 2. Run physics engine step
    self._step_physics()

    # 3. Compute observations and rewards
    observations = {}
    rewards = {}
    terminated = {}
    truncated = {}
    infos = {}

    costs = self._compute_costs()
    for i, agent in enumerate(self.agents):
      observations[agent] = self._build_landlord_obs(i)

      profit = self._compute_revenue(i) - costs
      shaping = self._occupancy_shaping(i)
      rewards[agent] = float(profit / self._reward_norm + shaping)

      terminated[agent] = False
      truncated[agent] = self._is_truncated

      infos[agent] = {
          "mean_price": float(np.mean(self._prices)),
          "vacancy_rate": float(self._last_result.vacancies / self._config.num_tenants),
      }

    # Pack full market state into landlord_0's info so the telemetry callback
    # can read it across subprocess boundaries. Other infos stay small.
    if self.agents:
      infos[self.agents[0]]["econ"] = {
          "prices": self._prices.copy(),
          "occupancy": np.asarray(self._last_result.occupancy, dtype=np.float32),
          "revenue": np.asarray(self._last_result.revenue, dtype=np.float32),
          "vacancies": int(self._last_result.vacancies),
      }

    # Roll the shaping baseline forward for next step's Δoccupancy.
    self._update_shaping_baseline()

    if self._is_truncated:
      self.agents = []

    return observations, rewards, terminated, truncated, infos

  def observation_space(self, agent: str) -> gymnasium.spaces.Box:
    return self._obs_space

  def action_space(self, agent: str) -> gymnasium.spaces.Discrete:
    return self._act_space
