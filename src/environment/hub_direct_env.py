"""
Gymnasium single-agent env for direct hub pricing.

The hub observes full market state and directly controls all N landlord prices
via discrete price adjustment actions. No landlord policies — the hub IS the
pricing algorithm for all subscribers.

This models the RealPage mechanism: a single algorithm sets prices for all
participating landlords using pooled market data, while tenants still choose
between landlords based on price, quality, and switching costs.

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
from ..physics.engine import PhysicsEngine, StepResult


class HubDirectPricingEnv(gymnasium.Env):
    """
    Single-agent env where the hub directly sets all landlord prices.

    Unlike HubTrainingEnv (recommendation mode), there are no frozen landlord
    policies. The hub's actions are applied directly as price multipliers.
    The reward is total market profit — the hub optimizes for all landlords.
    """

    metadata = {"render_modes": []}

    # Vectorized price multipliers matching ACTION_PRICE_MULTIPLIERS dict
    _MULTS = np.array([0.95, 0.99, 1.00, 1.01, 1.05])

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self._config = config or SimulationConfig()
        N = self._config.num_landlords

        # Hub observation: same as recommendation mode
        # Per-landlord: [occupancy, price_norm, expiry_risk, revenue_norm] × N
        # Market globals: [vacancy, mean_price_norm, total_revenue_norm]
        self.observation_space = gymnasium.spaces.Box(
            low=0.0, high=1.0, shape=(4 * N + 3,), dtype=np.float32,
        )

        # Hub action: one discrete price action per landlord, applied directly
        self.action_space = gymnasium.spaces.MultiDiscrete([5] * N)

        # Price tracker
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

        # Reward normalization (same as hub_spoke_env)
        expected_revenue = (
            self._config.initial_rent * self._config.num_tenants / N
        )
        expected_cost = self._config.marginal_cost * self._config.units_per_landlord
        self._reward_norm: float = max(expected_revenue - expected_cost, 1.0)
        self._revenue_norm: float = max(expected_revenue, 1.0)
        self._price_norm: float = self._config.price_norm

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[NDArray[np.float32], dict]:
        N = self._config.num_landlords

        if self._engine is None:
            if seed is not None:
                self._config.seed = seed
            self._engine = PhysicsEngine(config=self._config)
        else:
            self._engine.reset(seed=seed)

        # Randomize starting prices
        rng = np.random.default_rng(seed)
        spread = self._config.initial_price_noise
        noise = rng.uniform(1.0 - spread, 1.0 + spread, N)
        self._prices[:] = self._config.initial_rent * noise
        self._step_count = 0

        # Initial engine step
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()

        obs = self._build_observation()
        info = self._build_info()
        return obs, info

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

        # Step physics
        assert self._engine is not None
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()
        self._step_count += 1

        # Reward: total profit across all landlords (vectorized)
        costs = self._config.marginal_cost * self._config.units_per_landlord
        per_landlord_profit = self._last_result.revenue - costs
        total_profit = float(per_landlord_profit.sum())

        # Normalize by N so reward doesn't scale with landlord count
        reward = total_profit / (self._reward_norm * N)

        terminated = False
        truncated = self._step_count >= self._config.num_steps

        obs = self._build_observation()
        info = self._build_info(per_landlord_profit=per_landlord_profit)

        return obs, float(reward), terminated, truncated, info

    def _build_observation(self) -> NDArray[np.float32]:
        """Hub observation: same layout as HubSpokeHousingMarketEnv._build_hub_observation."""
        assert self._last_result is not None
        assert self._engine is not None
        result = self._last_result
        N = self._config.num_landlords
        units = self._config.units_per_landlord

        obs = np.zeros(4 * N + 3, dtype=np.float32)

        # Strided assignment: fill all N landlord features at once
        obs[0:4*N:4] = result.occupancy
        obs[1:4*N:4] = self._prices / self._price_norm
        obs[2:4*N:4] = self._cached_expiring_leases / (result.occupancy * units + 1.0)
        obs[3:4*N:4] = result.revenue / self._revenue_norm

        obs[4 * N + 0] = result.vacancies / self._config.num_tenants
        obs[4 * N + 1] = float(np.mean(self._prices)) / self._price_norm
        obs[4 * N + 2] = float(np.sum(result.revenue)) / (self._revenue_norm * N)

        return np.clip(obs, 0.0, 1.0)

    def _build_info(
        self,
        per_landlord_profit: Optional[NDArray[np.float32]] = None,
    ) -> dict:
        """Build info dict with per-landlord data for evaluation."""
        N = self._config.num_landlords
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
