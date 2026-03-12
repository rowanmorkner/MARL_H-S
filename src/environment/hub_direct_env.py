"""
Gymnasium single-agent env for direct hub pricing.

The hub observes full market state and directly controls all N landlord prices
via discrete price adjustment actions. No landlord policies — the hub IS the
pricing algorithm for all subscribers.

Observation space: Box(4*N + 3) — same as HubTrainingEnv.
Action space: MultiDiscrete([5]*N) — one price action per landlord, applied directly.
Reward: total landlord profit / reward_norm.
"""

from __future__ import annotations

from typing import Optional

import gymnasium
import numpy as np
from numpy.typing import NDArray

from ..config import SimulationConfig
from ._base import HousingEnvCore


class HubDirectPricingEnv(HousingEnvCore, gymnasium.Env):
    """
    Single-agent env where the hub directly sets all landlord prices.

    Unlike HubTrainingEnv (recommendation mode), there are no frozen landlord
    policies. The hub's actions are applied directly as price multipliers.
    The reward is total market profit — the hub optimizes for all landlords.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self._init_core(config)
        N = self._config.num_landlords

        self.observation_space = gymnasium.spaces.Box(
            low=0.0, high=1.0, shape=(4 * N + 3,), dtype=np.float32,
        )
        self.action_space = gymnasium.spaces.MultiDiscrete([5] * N)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[NDArray[np.float32], dict]:
        self._reset_core(seed)
        return self._build_hub_obs(), self._build_info()

    def step(
        self,
        action: NDArray[np.int64],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict]:
        N = self._config.num_landlords
        action = np.asarray(action, dtype=np.int64)

        # Apply hub's price actions directly (vectorized)
        self._prices[:] = np.clip(
            self._prices * self._MULTS[action],
            self._price_floor, self._price_ceiling,
        )

        self._step_physics()

        # Reward: total profit across all landlords (vectorized)
        costs = self._compute_costs()
        per_landlord_profit = self._last_result.revenue - costs
        total_profit = float(per_landlord_profit.sum())

        # Normalize by N so reward doesn't scale with landlord count
        reward = total_profit / (self._reward_norm * N)

        obs = self._build_hub_obs()
        info = self._build_info(per_landlord_profit=per_landlord_profit)

        return obs, float(reward), False, self._is_truncated, info

    def _build_info(
        self,
        per_landlord_profit: Optional[NDArray[np.float32]] = None,
    ) -> dict:
        """Build info dict with per-landlord data for evaluation."""
        result = self._last_result

        info: dict = {
            "prices": self._prices.copy(),
            "mean_price": float(np.mean(self._prices)),
        }

        if result is not None:
            info["occupancy"] = result.occupancy.copy()
            info["vacancy_rate"] = float(result.vacancies / self._config.num_tenants)
            info["revenue"] = result.revenue.copy()

        if per_landlord_profit is not None:
            info["per_landlord_profit"] = per_landlord_profit.copy()

        return info
