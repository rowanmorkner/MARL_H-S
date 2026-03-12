"""
Gymnasium single-agent env for partial hub adoption.

The hub controls K out of N landlords ("adopted"). The remaining N-K
landlords use a frozen IPPO policy and compete independently.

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
from ._base import HousingEnvCore


class HubPartialAdoptionEnv(HousingEnvCore, gymnasium.Env):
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

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        frozen_ippo: Optional[Any] = None,
        num_adopted: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self._init_core(config)
        N = self._config.num_landlords
        self._frozen_ippo = frozen_ippo
        self._num_adopted = num_adopted if num_adopted is not None else N // 2
        K = self._num_adopted

        assert 0 < K < N, f"num_adopted ({K}) must be between 1 and {N-1}"

        # Hub observes ALL N landlords (information advantage from pooled data)
        self.observation_space = gymnasium.spaces.Box(
            low=0.0, high=1.0, shape=(4 * N + 3,), dtype=np.float32,
        )

        # Hub only controls adopted landlords' prices
        self.action_space = gymnasium.spaces.MultiDiscrete([5] * K)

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
        K = self._num_adopted
        action = np.asarray(action, dtype=np.int64)

        # 1. Apply hub's price actions to adopted landlords (indices 0..K-1)
        self._prices[:K] = np.clip(
            self._prices[:K] * self._MULTS[action[:K]],
            self._price_floor, self._price_ceiling,
        )

        # 2. Get independent landlords' actions from frozen IPPO (indices K..N-1)
        if self._frozen_ippo is not None:
            obs_batch = self._build_landlord_obs_batch(K, N - K)
            indep_actions, _ = self._frozen_ippo.predict(
                obs_batch, deterministic=True,
            )
            self._prices[K:] = np.clip(
                self._prices[K:] * self._MULTS[indep_actions],
                self._price_floor, self._price_ceiling,
            )

        # 3. Step physics with all N prices
        self._step_physics()

        # 4. Reward: total profit of ADOPTED landlords only
        costs = self._compute_costs()
        per_landlord_profit = self._last_result.revenue - costs
        adopted_profit = float(per_landlord_profit[:K].sum())
        reward = adopted_profit / (self._reward_norm * K)

        obs = self._build_hub_obs()
        info = self._build_info(per_landlord_profit=per_landlord_profit)

        return obs, float(reward), False, self._is_truncated, info

    def set_frozen_ippo(self, policy: Any) -> None:
        """Hot-swap the frozen IPPO policy without recreating the env."""
        self._frozen_ippo = policy

    def _build_info(
        self,
        per_landlord_profit: Optional[NDArray[np.float32]] = None,
    ) -> dict:
        """Build info dict with per-landlord data for evaluation."""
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
