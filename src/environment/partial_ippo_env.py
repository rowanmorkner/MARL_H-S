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
from ._base import HousingEnvCore


class PartialAdoptionIPPOEnv(HousingEnvCore, ParallelEnv):
    """
    Multi-agent env for training independent landlords in partial adoption.

    K adopted landlords (indices 0..K-1) use a frozen hub policy.
    N-K independent landlords (indices K..N-1) are PettingZoo agents.
    """

    metadata = {"name": "partial_adoption_ippo_v0", "render_modes": []}

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        frozen_hub_policy: Optional[Any] = None,
        num_adopted: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        self._init_core(config)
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
        self.agents = list(self.possible_agents)
        self._reset_core(seed)

        K = self._num_adopted
        observations = {
            agent: self._build_landlord_obs(K + i)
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
            hub_obs = self._build_hub_obs()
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
        self._step_physics()

        # 4. Build returns for independent agents only
        observations = {}
        rewards = {}
        terminated = {}
        truncated = {}
        infos = {}

        costs = self._compute_costs()

        for i, agent in enumerate(self.agents):
            phys_idx = K + i
            observations[agent] = self._build_landlord_obs(phys_idx)

            profit = float(self._last_result.revenue[phys_idx]) - costs
            rewards[agent] = float(profit / self._reward_norm)

            terminated[agent] = False
            truncated[agent] = self._is_truncated
            infos[agent] = {
                "mean_price": float(np.mean(self._prices)),
                "adopted_mean_price": float(np.mean(self._prices[:K])),
                "independent_mean_price": float(np.mean(self._prices[K:])),
                "vacancy_rate": float(self._last_result.vacancies / self._config.num_tenants),
            }

        if self._is_truncated:
            self.agents = []

        return observations, rewards, terminated, truncated, infos

    def set_frozen_hub_policy(self, policy: Any) -> None:
        """Hot-swap the frozen hub policy without recreating the env."""
        self._frozen_hub = policy

    def observation_space(self, agent: str) -> gymnasium.spaces.Box:
        return self._obs_space

    def action_space(self, agent: str) -> gymnasium.spaces.Discrete:
        return self._act_space
