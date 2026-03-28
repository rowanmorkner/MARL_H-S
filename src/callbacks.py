"""
Economic telemetry callback for IPPO training.

Logs market-level and per-agent economic metrics to TensorBoard at each
rollout step, giving visibility into price dynamics, collusion signals,
and welfare indicators during training.

Usage:
    from src.callbacks import EconTelemetryCallback

    callback = EconTelemetryCallback(
        sim_config=sim_config,
        vec_env=vec_env,
        verbose=0,
    )
    model.learn(total_timesteps=N, callback=callback)
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.config import SimulationConfig

if TYPE_CHECKING:
    from src.environment import HousingMarketEnv


def _unwrap_housing_env(vec_env: Any) -> HousingMarketEnv | None:
    """
    Walk the SuperSuit/SB3 wrapper chain to find the HousingMarketEnv.

    Wrapper chain (outside-in):
      SB3VecEnvAdapter -> ConcatVecEnv -> MarkovVectorEnv -> HousingMarketEnv

    Returns the HousingMarketEnv instance, or None if not found.
    """
    # Avoid circular import — only needed for isinstance check
    from src.environment import HousingMarketEnv

    env = vec_env

    # Peel through our SB3VecEnvAdapter
    if hasattr(env, "_vec_env"):
        env = env._vec_env

    # Peel through ConcatVecEnv (has .vec_envs list)
    if hasattr(env, "vec_envs"):
        env = env.vec_envs[0]

    # Peel through MarkovVectorEnv (has .par_env)
    if hasattr(env, "par_env"):
        env = env.par_env

    # Should now be HousingMarketEnv
    if isinstance(env, HousingMarketEnv):
        return env

    return None


class EconTelemetryCallback(BaseCallback):
    """
    SB3 callback that logs economic metrics to TensorBoard each rollout step.

    Metrics logged (all under the "econ/" prefix):
      - econ/market_mean_price: average price across all landlords
      - econ/price_dispersion: std dev of prices (convergence indicator)
      - econ/collusion_index: (mean_price - marginal_cost) / (ceiling - marginal_cost)
      - econ/market_vacancy_rate: fraction of tenants without a landlord
      - econ/mean_occupancy: average occupancy fraction across landlords
      - econ/mean_revenue: average landlord revenue
      - econ/mean_reward: mean reward across agents this step
      - econ/policy_entropy: entropy from the latest PPO update (exploration indicator)
      - econ/agent_N_price: individual landlord prices (for <= 10 landlords)

    The collusion index uses marginal_cost as the competitive baseline and the
    env's price ceiling as a proxy monopoly price. An index of 0 means prices
    equal marginal cost (perfect competition), 1 means prices at the ceiling.
    """

    def __init__(
        self,
        sim_config: SimulationConfig,
        vec_env,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._sim_config = sim_config
        self._vec_env = vec_env

        # Unwrap to get direct access to HousingMarketEnv internals
        self._housing_env = _unwrap_housing_env(vec_env)
        if self._housing_env is None:
            raise RuntimeError(
                "EconTelemetryCallback: could not unwrap HousingMarketEnv "
                "from the VecEnv wrapper chain."
            )

        # Competitive baseline and monopoly proxy for collusion index
        self._marginal_cost = sim_config.marginal_cost
        # REVIEW(zen): Accessing private attributes (_price_ceiling, _prices, _last_result)
        # couples this callback tightly to HousingMarketEnv internals. Add public accessors.
        self._price_ceiling = self._housing_env._price_ceiling

        # Rolling window for reward smoothing (last 100 steps)
        self._recent_rewards: deque[float] = deque(maxlen=100)

    def _on_step(self) -> bool:
        """Called after each env.step() inside the rollout collection."""
        assert self._housing_env is not None  # guaranteed by __init__ RuntimeError guard
        env = self._housing_env

        # --- Extract economic state from the underlying env ---
        prices = env._prices.copy()
        num_landlords = self._sim_config.num_landlords
        num_tenants = self._sim_config.num_tenants

        # Market-level price metrics
        mean_price = float(np.mean(prices))
        price_std = float(np.std(prices))

        # Collusion index: 0 = competitive (marginal cost), 1 = monopoly (ceiling)
        price_range = self._price_ceiling - self._marginal_cost  # REVIEW(bug): ZeroDivisionError if price_ceiling == marginal_cost.
        if price_range <= 0:
            # Degenerate case: no spread between marginal cost and price ceiling.
            # Treat as perfectly competitive for telemetry purposes.
            collusion_index = 0.0
        else:
            collusion_index = (mean_price - self._marginal_cost) / price_range
            collusion_index = float(np.clip(collusion_index, 0.0, 1.0))

        # Occupancy and vacancy from last engine step
        last_result = env._last_result
        if last_result is not None:
            mean_occupancy = float(np.mean(last_result.occupancy))
            vacancy_rate = float(last_result.vacancies / num_tenants)
            mean_revenue = float(np.mean(last_result.revenue))
        else:
            mean_occupancy = 0.0
            vacancy_rate = 0.0
            mean_revenue = 0.0

        # Reward from SB3's locals (raw rewards this step, shape: (num_envs,))
        rewards = self.locals.get("rewards")
        if rewards is not None:
            mean_reward = float(np.mean(rewards))
            self._recent_rewards.append(mean_reward)
        else:
            mean_reward = 0.0

        # Rolling average reward for smoother signal
        rolling_reward = (
            float(np.mean(self._recent_rewards))
            if self._recent_rewards
            else 0.0
        )

        # --- Log to TensorBoard ---
        # Market dynamics
        self.logger.record("econ/market_mean_price", mean_price)
        self.logger.record("econ/price_dispersion", price_std)
        self.logger.record("econ/collusion_index", collusion_index)

        # Supply/demand
        self.logger.record("econ/market_vacancy_rate", vacancy_rate)
        self.logger.record("econ/mean_occupancy", mean_occupancy)
        # REVIEW(zen): mean_utilization is identical to mean_occupancy — redundant metric. Remove one.
        # Utilization = same as occupancy (now tenants/units, not tenants/total)
        self.logger.record("econ/mean_utilization", mean_occupancy)
        self.logger.record("econ/mean_revenue", mean_revenue)

        # Reward tracking
        self.logger.record("econ/mean_reward", mean_reward)
        self.logger.record("econ/rolling_reward_100", rolling_reward)

        # Per-agent prices (only when small enough to be readable)
        if num_landlords <= 10:
            for i in range(num_landlords):
                self.logger.record(f"econ/agent_{i}_price", float(prices[i]))

        # Policy entropy — extracted from SB3's internal logger after each update.
        # SB3 logs "train/entropy_loss" during the training phase; we mirror it
        # as a convenience. Only available after the first PPO update.
        if self.model is not None and hasattr(self.model, "logger"):
            name_to_value = getattr(self.model.logger, "name_to_value", {})
            entropy = name_to_value.get("train/entropy_loss")
            if entropy is not None:
                # SB3 logs entropy as negative (it's a loss), flip sign
                self.logger.record("econ/policy_entropy", -float(entropy))

        return True  # Continue training
