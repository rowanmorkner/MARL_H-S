"""
Economic telemetry callback for IPPO training.

Logs market-level and per-agent economic metrics to TensorBoard at each
rollout step. Works in both in-process and subprocess vec-env modes because
it reads market state from the infos dict (marshaled by SB3) rather than
introspecting the env directly.

Usage:
    from src.callbacks import EconTelemetryCallback

    callback = EconTelemetryCallback(sim_config=sim_config, verbose=0)
    model.learn(total_timesteps=N, callback=callback)
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.config import SimulationConfig


class EconTelemetryCallback(BaseCallback):
    """
    SB3 callback that logs economic metrics to TensorBoard each rollout step.

    Metrics logged (all under the "econ/" prefix):
      - econ/market_mean_price: average price across all landlords
      - econ/price_dispersion: std dev of prices (convergence indicator)
      - econ/lerner_index: (mean_price - marginal_cost) / mean_price
      - econ/market_vacancy_rate: fraction of tenants without a landlord
      - econ/mean_occupancy: average occupancy fraction across landlords
      - econ/mean_revenue: average landlord revenue
      - econ/mean_reward: mean reward across agents this step
      - econ/policy_entropy: entropy from the latest PPO update
      - econ/agent_N_price: individual landlord prices (for <= 10 landlords)

    The Lerner index is (mean_price - marginal_cost) / mean_price: 0 = prices
    at marginal cost (perfect competition), →1 = monopoly-style markup. No
    ceiling needed, so it stays valid when prices drift unbounded.

    Market state (prices, occupancy, revenue, vacancies) arrives via the
    infos dict populated by HousingMarketEnv.step(). When num_vec_envs > 1,
    multiple vec copies each post their own 'econ' payload; we average
    across copies to get a stable market-level signal.
    """

    def __init__(
        self,
        sim_config: SimulationConfig,
        verbose: int = 0,
        models: list | None = None,
        # kept for backward compat; no longer used for env introspection.
        vec_env: Any = None,
    ):
        super().__init__(verbose)
        self._sim_config = sim_config
        self._models = models
        self._marginal_cost = sim_config.marginal_cost
        self._recent_rewards: deque[float] = deque(maxlen=100)

    def _collect_econ(self) -> dict[str, Any] | None:
        """Average the 'econ' payloads across vec-env copies. Returns None if
        no info this step carries econ state (e.g. between episodes)."""
        infos = self.locals.get("infos")
        if not infos:
            return None

        prices_list, occ_list, rev_list, vac_list = [], [], [], []
        for info in infos:
            econ = info.get("econ") if isinstance(info, dict) else None
            if econ is None:
                continue
            prices_list.append(econ["prices"])
            occ_list.append(econ["occupancy"])
            rev_list.append(econ["revenue"])
            vac_list.append(econ["vacancies"])

        if not prices_list:
            return None

        return {
            "prices": np.mean(np.stack(prices_list), axis=0),
            "occupancy": np.mean(np.stack(occ_list), axis=0),
            "revenue": np.mean(np.stack(rev_list), axis=0),
            "vacancies": float(np.mean(vac_list)),
        }

    def _on_step(self) -> bool:
        num_landlords = self._sim_config.num_landlords
        num_tenants = self._sim_config.num_tenants

        econ = self._collect_econ()
        if econ is not None:
            prices = econ["prices"]
            mean_price = float(np.mean(prices))
            price_std = float(np.std(prices))
            mean_occupancy = float(np.mean(econ["occupancy"]))
            vacancy_rate = float(econ["vacancies"] / num_tenants)
            mean_revenue = float(np.mean(econ["revenue"]))

            lerner = 0.0 if mean_price <= 0 else (mean_price - self._marginal_cost) / mean_price
            lerner = float(np.clip(lerner, 0.0, 1.0))

            self.logger.record("econ/market_mean_price", mean_price)
            self.logger.record("econ/price_dispersion", price_std)
            self.logger.record("econ/lerner_index", lerner)
            self.logger.record("econ/market_vacancy_rate", vacancy_rate)
            self.logger.record("econ/mean_occupancy", mean_occupancy)
            self.logger.record("econ/mean_revenue", mean_revenue)

            if num_landlords <= 10:
                for i in range(num_landlords):
                    self.logger.record(f"econ/agent_{i}_price", float(prices[i]))

        # Reward tracking (works regardless of whether econ was populated)
        rewards = self.locals.get("rewards")
        if rewards is not None:
            mean_reward = float(np.mean(rewards))
            self._recent_rewards.append(mean_reward)
        else:
            mean_reward = 0.0
        rolling_reward = (
            float(np.mean(self._recent_rewards)) if self._recent_rewards else 0.0
        )
        self.logger.record("econ/mean_reward", mean_reward)
        self.logger.record("econ/rolling_reward_100", rolling_reward)

        # Policy entropy — SB3 logs it as negative (it's a loss), so we flip.
        if self._models:
            entropies = []
            for i, m in enumerate(self._models):
                name_to_value = getattr(getattr(m, "logger", None), "name_to_value", {})
                e = name_to_value.get("train/entropy_loss")
                if e is None:
                    continue
                val = -float(e)
                entropies.append(val)
                self.logger.record(f"econ/policy_entropy_landlord_{i}", val)
            if entropies:
                self.logger.record("econ/policy_entropy_mean", float(np.mean(entropies)))
        elif self.model is not None and hasattr(self.model, "logger"):
            name_to_value = getattr(self.model.logger, "name_to_value", {})
            entropy = name_to_value.get("train/entropy_loss")
            if entropy is not None:
                self.logger.record("econ/policy_entropy", -float(entropy))

        return True
