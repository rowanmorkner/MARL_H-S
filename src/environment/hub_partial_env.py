"""
Gymnasium single-agent env for partial hub adoption.

The hub controls K out of N landlords ("adopted"). The remaining N-K
landlords use a frozen IPPO policy and compete independently.

This models partial RealPage adoption: some landlords subscribe to the
algorithm while others set prices independently. The hub observes the
full market (all N landlords) but only controls adopted landlords' prices.

Observation space: Box(4*N + 3) — full market state (same as direct mode).
Action space: MultiDiscrete([5]*K) — one price action per adopted landlord.
Reward: total profit of adopted landlords / (reward_norm * K).
"""

from __future__ import annotations

from typing import Any, Optional

import gymnasium
import numpy as np
from numpy.typing import NDArray

from ..config import SimulationConfig
from ..physics.engine import PhysicsEngine, StepResult


class HubPartialAdoptionEnv(gymnasium.Env):
    """
    Single-agent env where the hub controls K of N landlords' prices.

    The remaining N-K landlords use a frozen IPPO model. The hub's reward
    is total profit of its K subscribers only — it doesn't benefit from
    independent landlords' profits.

    Args:
        config: Simulation config (num_landlords = total N).
        frozen_ippo: Trained PPO model for independent landlords.
        num_adopted: Number of hub-controlled landlords (K). Defaults to N//2.
    """

    metadata = {"render_modes": []}

    # Vectorized price multipliers matching ACTION_PRICE_MULTIPLIERS dict
    _MULTS = np.array([0.95, 0.99, 1.00, 1.01, 1.05])

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        frozen_ippo: Optional[Any] = None,
        num_adopted: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self._config = config or SimulationConfig()
        N = self._config.num_landlords
        self._frozen_ippo = frozen_ippo
        self._num_adopted = num_adopted if num_adopted is not None else N // 2
        K = self._num_adopted

        assert 0 < K < N, f"num_adopted ({K}) must be between 1 and {N-1}"

        # Hub observes ALL N landlords (information advantage from pooled data)
        # Per-landlord: [occupancy, price_norm, expiry_risk, revenue_norm] x N
        # Market globals: [vacancy, mean_price_norm, total_revenue_norm]
        self.observation_space = gymnasium.spaces.Box(
            low=0.0, high=1.0, shape=(4 * N + 3,), dtype=np.float32,
        )

        # Hub only controls adopted landlords' prices
        self.action_space = gymnasium.spaces.MultiDiscrete([5] * K)

        # Price tracker for ALL landlords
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

        # Reward normalization — based on adopted landlords only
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

        # Randomize starting prices for ALL landlords
        rng = np.random.default_rng(seed)
        spread = self._config.initial_price_noise
        noise = rng.uniform(1.0 - spread, 1.0 + spread, N)
        self._prices[:] = self._config.initial_rent * noise
        self._step_count = 0

        # Initial engine step
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()

        obs = self._build_hub_observation()
        info = self._build_info()
        return obs, info

    def step(
        self,
        action: NDArray[np.int64],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict]:
        N = self._config.num_landlords
        K = self._num_adopted
        action = np.asarray(action, dtype=np.int64)

        # 1. Apply hub's price actions to adopted landlords (indices 0..K-1)
        self._prices[:K] = np.clip(
            self._prices[:K] * self._MULTS[action[:K]],
            self._price_floor, self._price_ceiling,
        )

        # 2. Get independent landlords' actions from frozen IPPO (indices K..N-1)
        #    Batched: build all (N-K) observations at once, single predict call
        if self._frozen_ippo is not None:
            obs_batch = self._build_all_independent_observations()
            indep_actions, _ = self._frozen_ippo.predict(
                obs_batch, deterministic=True,
            )
            self._prices[K:] = np.clip(
                self._prices[K:] * self._MULTS[indep_actions],
                self._price_floor, self._price_ceiling,
            )

        # 3. Step physics with all N prices
        assert self._engine is not None
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()
        self._step_count += 1

        # 4. Reward: total profit of ADOPTED landlords only
        costs = self._config.marginal_cost * self._config.units_per_landlord
        per_landlord_profit = self._last_result.revenue - costs
        adopted_profit = float(per_landlord_profit[:K].sum())
        reward = adopted_profit / (self._reward_norm * K)

        terminated = False
        truncated = self._step_count >= self._config.num_steps

        obs = self._build_hub_observation()
        info = self._build_info(per_landlord_profit=per_landlord_profit)

        return obs, float(reward), terminated, truncated, info

    def _build_hub_observation(self) -> NDArray[np.float32]:
        """Hub observation: full market state for all N landlords."""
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

    def _build_all_independent_observations(self) -> NDArray[np.float32]:
        """
        Build all (N-K) independent landlord observations as a single batch.

        Returns shape (N-K, 5) array suitable for batched predict().
        Layout per row: [occupancy, price_norm, expiry_risk, market_mean_norm, vacancy]
        """
        assert self._last_result is not None
        result = self._last_result
        K = self._num_adopted
        units = self._config.units_per_landlord

        occupancies = result.occupancy[K:]
        price_norms = self._prices[K:] / self._price_norm
        expiry_risks = self._cached_expiring_leases[K:] / (occupancies * units + 1.0)
        market_mean = np.mean(self._prices) / self._price_norm
        vacancy = result.vacancies / self._config.num_tenants

        n_indep = len(occupancies)
        obs = np.column_stack([
            occupancies,
            price_norms,
            expiry_risks,
            np.full(n_indep, market_mean),
            np.full(n_indep, vacancy),
        ]).astype(np.float32)
        return np.clip(obs, 0.0, 1.0)

    def _build_info(
        self,
        per_landlord_profit: Optional[NDArray[np.float32]] = None,
    ) -> dict:
        """Build info dict with per-landlord data for evaluation."""
        N = self._config.num_landlords
        K = self._num_adopted
        result = self._last_result

        info: dict = {
            "prices": self._prices.copy(),
            "mean_price": float(np.mean(self._prices)),
            "adopted_mean_price": float(np.mean(self._prices[:K])),
            "independent_mean_price": float(np.mean(self._prices[K:])),
            "num_adopted": K,
        }

        if result is not None:
            info["occupancy"] = result.occupancy.copy()
            info["vacancy_rate"] = float(result.vacancies / self._config.num_tenants)
            info["revenue"] = result.revenue.copy()

        if per_landlord_profit is not None:
            info["per_landlord_profit"] = per_landlord_profit.copy()

        return info
