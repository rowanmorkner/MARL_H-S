"""
PettingZoo ParallelEnv for training independent landlords in partial adoption.

Only the N-K independent landlords are PettingZoo agents. The K adopted
landlords' prices are set by a frozen hub policy internally. This is the
"reverse" of HubPartialAdoptionEnv, used during Phase A of alternating
optimization.

Landlord indexing convention (same as HubPartialAdoptionEnv):
  - Adopted landlords: physical indices 0..K-1 (frozen hub controls)
  - Independent landlords: physical indices K..N-1 (IPPO agents)

Observation space: Box(5,) — same as HousingMarketEnv (control).
Action space: Discrete(5) — same as HousingMarketEnv (control).
"""

from __future__ import annotations

from typing import Any, Optional

import gymnasium
import numpy as np
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from ..config import SimulationConfig
from ..physics.engine import PhysicsEngine, StepResult


class PartialAdoptionIPPOEnv(ParallelEnv):
    """
    Multi-agent env for training independent landlords in partial adoption.

    K adopted landlords (indices 0..K-1) use a frozen hub policy.
    N-K independent landlords (indices K..N-1) are PettingZoo agents.
    """

    metadata = {"name": "partial_adoption_ippo_v0", "render_modes": []}

    # Vectorized price multipliers matching ACTION_PRICE_MULTIPLIERS
    _MULTS = np.array([0.95, 0.99, 1.00, 1.01, 1.05])

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        frozen_hub_policy: Optional[Any] = None,
        num_adopted: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        self._config = config or SimulationConfig()
        self.render_mode = render_mode
        N = self._config.num_landlords
        self._frozen_hub = frozen_hub_policy
        self._num_adopted = num_adopted if num_adopted is not None else N // 2
        K = self._num_adopted

        assert 0 < K < N, f"num_adopted ({K}) must be between 1 and {N-1}"

        # Only independent landlords are PettingZoo agents
        n_indep = N - K
        self.possible_agents = [
            f"landlord_{i}" for i in range(n_indep)
        ]

        # Price tracker for ALL N landlords
        self._prices: NDArray[np.float32] = np.full(
            N, self._config.initial_rent, dtype=np.float32,
        )
        self._price_floor: float = self._config.price_floor
        self._price_ceiling: float = self._config.price_ceiling

        # Physics engine
        self._engine: Optional[PhysicsEngine] = None
        self._last_result: Optional[StepResult] = None
        self._cached_expiring_leases: Optional[NDArray] = None
        self._step_count: int = 0

        # Reward normalization (per-landlord, same formula as HousingMarketEnv)
        expected_revenue = (
            self._config.initial_rent * self._config.num_tenants / N
        )
        expected_cost = self._config.marginal_cost * self._config.units_per_landlord
        self._reward_norm: float = max(expected_revenue - expected_cost, 1.0)
        self._revenue_norm: float = max(expected_revenue, 1.0)
        self._price_norm: float = self._config.price_norm

        # Spaces — same 5-dim obs as HousingMarketEnv (control)
        self._obs_space = gymnasium.spaces.Box(
            low=0.0, high=1.0, shape=(5,), dtype=np.float32,
        )
        self._act_space = gymnasium.spaces.Discrete(5)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict]]:
        N = self._config.num_landlords

        self.agents = list(self.possible_agents)

        if self._engine is None:
            if seed is not None:
                self._config.seed = seed
            self._engine = PhysicsEngine(config=self._config)
        else:
            self._engine.reset(seed=seed)

        # Randomize starting prices for ALL N landlords
        rng = np.random.default_rng(seed)
        spread = self._config.initial_price_noise
        noise = rng.uniform(1.0 - spread, 1.0 + spread, N)
        self._prices[:] = self._config.initial_rent * noise
        self._step_count = 0

        # Initial engine step
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()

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
        K = self._num_adopted

        # 1. Apply frozen hub's price actions to adopted landlords (0..K-1)
        if self._frozen_hub is not None:
            hub_obs = self._build_hub_observation()
            hub_actions = self._frozen_hub(hub_obs)
            hub_actions = np.asarray(hub_actions, dtype=np.int64)
            self._prices[:K] = np.clip(
                self._prices[:K] * self._MULTS[hub_actions[:K]],
                self._price_floor, self._price_ceiling,
            )
        # else: adopted landlords hold (prices unchanged) — used in epoch 0

        # 2. Apply independent landlords' actions (K..N-1) — vectorized
        indep_actions = np.array(
            [actions[agent] for agent in self.agents], dtype=np.int64,
        )
        self._prices[K:] = np.clip(
            self._prices[K:] * self._MULTS[indep_actions],
            self._price_floor, self._price_ceiling,
        )

        # 3. Step physics
        assert self._engine is not None
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()
        self._step_count += 1

        # 4. Build returns for independent agents only
        observations = {}
        rewards = {}
        terminated = {}
        truncated = {}
        infos = {}

        costs = self._config.marginal_cost * self._config.units_per_landlord

        for i, agent in enumerate(self.agents):
            phys_idx = K + i
            observations[agent] = self._get_observation(i)

            profit = float(self._last_result.revenue[phys_idx]) - costs
            rewards[agent] = float(profit / self._reward_norm)

            terminated[agent] = False
            truncated[agent] = self._step_count >= self._config.num_steps
            infos[agent] = {
                "mean_price": float(np.mean(self._prices)),
                "adopted_mean_price": float(np.mean(self._prices[:K])),
                "independent_mean_price": float(np.mean(self._prices[K:])),
                "vacancy_rate": float(self._last_result.vacancies / self._config.num_tenants),
            }

        if self._step_count >= self._config.num_steps:
            self.agents = []

        return observations, rewards, terminated, truncated, infos

    def observation_space(self, agent: str) -> gymnasium.spaces.Box:
        return self._obs_space

    def action_space(self, agent: str) -> gymnasium.spaces.Discrete:
        return self._act_space

    def _get_observation(self, agent_idx: int) -> NDArray[np.float32]:
        """Build 5-dim obs for independent landlord at agent_idx (0-based within independents)."""
        assert self._last_result is not None
        K = self._num_adopted
        phys_idx = K + agent_idx
        result = self._last_result
        units = self._config.units_per_landlord

        my_occupancy = float(result.occupancy[phys_idx])
        my_rent_norm = self._prices[phys_idx] / self._price_norm

        expiring = self._cached_expiring_leases[phys_idx]
        my_tenant_count = result.occupancy[phys_idx] * units
        my_expiry_risk = expiring / (my_tenant_count + 1.0)

        market_mean_norm = float(np.mean(self._prices)) / self._price_norm
        market_vacancy = result.vacancies / self._config.num_tenants

        obs = np.array(
            [my_occupancy, my_rent_norm, my_expiry_risk, market_mean_norm, market_vacancy],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def _build_hub_observation(self) -> NDArray[np.float32]:
        """Build full market obs for the frozen hub (same layout as HubPartialAdoptionEnv)."""
        assert self._last_result is not None
        result = self._last_result
        N = self._config.num_landlords
        units = self._config.units_per_landlord

        obs = np.zeros(4 * N + 3, dtype=np.float32)

        obs[0:4*N:4] = result.occupancy
        obs[1:4*N:4] = self._prices / self._price_norm
        obs[2:4*N:4] = self._cached_expiring_leases / (result.occupancy * units + 1.0)
        obs[3:4*N:4] = result.revenue / self._revenue_norm

        obs[4*N + 0] = result.vacancies / self._config.num_tenants
        obs[4*N + 1] = float(np.mean(self._prices)) / self._price_norm
        obs[4*N + 2] = float(np.sum(result.revenue)) / (self._revenue_norm * N)

        return np.clip(obs, 0.0, 1.0)
