"""
HousingEnvCore mixin — shared state, reset, physics, and observation builders.

Factored out of the 5 environment files to eliminate duplicated init, reset,
step, and observation logic.  Framework-agnostic (works with both PettingZoo
ParallelEnv and Gymnasium Env).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from ..config import SimulationConfig
from ..physics.engine import PhysicsEngine, StepResult
from ._utils import sample_episode_rent, log_price_obs


class HousingEnvCore:
    """Mixin providing shared environment state, reset, physics, and obs builders."""

    # Vectorized price multipliers: -5%, -1%, hold, +1%, +5%
    _MULTS = np.array([0.95, 0.99, 1.00, 1.01, 1.05])

    # ---- Init / Reset / Step primitives ----

    def _init_core(self, config: Optional[SimulationConfig] = None) -> None:
        """Common __init__ setup shared by all environment variants."""
        self._config = config or SimulationConfig()
        N = self._config.num_landlords

        self._prices: NDArray[np.float32] = np.full(
            N, self._config.initial_rent, dtype=np.float32,
        )
        self._price_floor: float = self._config.price_floor
        self._price_ceiling: float = self._config.price_ceiling
        self._step_count: int = 0

        self._engine: Optional[PhysicsEngine] = None
        self._last_result: Optional[StepResult] = None
        self._cached_expiring_leases: Optional[NDArray] = None

        # Reward / observation normalization constants
        expected_revenue = (
            self._config.initial_rent * self._config.num_tenants / N
        )
        expected_cost = self._config.marginal_cost * self._config.units_per_landlord
        self._reward_norm: float = max(expected_revenue - expected_cost, 1.0)
        self._revenue_norm: float = max(expected_revenue, 1.0)
        self._price_norm: float = self._config.price_norm

    def _reset_core(
        self, seed: Optional[int] = None,
    ) -> tuple[np.random.Generator, float]:
        """
        Common reset logic: create/reset engine, randomize prices, run initial step.

        Returns (rng, episode_rent) so subclasses can do additional sampling.
        """
        N = self._config.num_landlords

        rng = np.random.default_rng(seed)
        episode_rent = sample_episode_rent(rng, self._config)

        if self._engine is None:
            if seed is not None:
                self._config.seed = seed
            self._engine = PhysicsEngine(config=self._config)
            self._engine.reset(seed=seed, initial_price=episode_rent)
        else:
            self._engine.reset(seed=seed, initial_price=episode_rent)

        # Randomize starting prices around sampled episode rent
        spread = self._config.initial_price_noise
        noise = rng.uniform(1.0 - spread, 1.0 + spread, N)
        self._prices[:] = episode_rent * noise
        self._step_count = 0

        # Recompute normalization for this episode's rent level
        expected_revenue = episode_rent * self._config.num_tenants / N
        expected_cost = self._config.marginal_cost * self._config.units_per_landlord
        self._reward_norm = max(expected_revenue - expected_cost, 1.0)
        self._revenue_norm = max(expected_revenue, 1.0)

        # Run one engine step with initial prices to get baseline metrics
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()

        return rng, episode_rent

    def _step_physics(self) -> None:
        """Run engine.step() with current prices, update caches, increment counter."""
        assert self._engine is not None, "call reset() before step()"
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()
        self._step_count += 1

    @property
    def _is_truncated(self) -> bool:
        return self._step_count >= self._config.num_steps

    # ---- Cost / Revenue helpers ----

    def _compute_costs(self) -> float:
        """Total monthly cost for a landlord (constant across all agents)."""
        return self._config.marginal_cost * self._config.units_per_landlord

    def _compute_revenue(self, agent_idx: int) -> float:
        """Total monthly revenue for a landlord from rent collection."""
        assert self._last_result is not None, "call reset() before _compute_revenue()"
        return float(self._last_result.revenue[agent_idx])

    # ---- Observation builders ----

    def _build_landlord_obs(self, phys_idx: int) -> NDArray[np.float32]:
        """
        Build 5-dim normalized observation for one landlord.

        Dims: [occupancy, rent_norm, expiry_risk, market_mean_norm, vacancy]
        """
        assert self._last_result is not None
        result = self._last_result
        units = self._config.units_per_landlord

        my_occupancy = float(result.occupancy[phys_idx])
        my_rent_norm = log_price_obs(self._prices[phys_idx], self._price_norm)

        expiring = self._cached_expiring_leases[phys_idx]
        my_tenant_count = result.occupancy[phys_idx] * units
        my_expiry_risk = expiring / (my_tenant_count + 1.0)

        market_mean_norm = float(log_price_obs(np.mean(self._prices), self._price_norm))
        market_vacancy = result.vacancies / self._config.num_tenants

        obs = np.array(
            [my_occupancy, my_rent_norm, my_expiry_risk, market_mean_norm, market_vacancy],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def _build_landlord_obs_batch(
        self, start: int, count: int,
    ) -> NDArray[np.float32]:
        """
        Build (count, 5) batch of landlord observations starting at physics index `start`.
        """
        assert self._last_result is not None
        result = self._last_result
        units = self._config.units_per_landlord
        end = start + count

        occupancies = result.occupancy[start:end]
        price_norms = log_price_obs(self._prices[start:end], self._price_norm)
        expiry_risks = (
            self._cached_expiring_leases[start:end] / (occupancies * units + 1.0)
        )
        market_mean = log_price_obs(np.mean(self._prices), self._price_norm)
        vacancy = result.vacancies / self._config.num_tenants

        obs = np.column_stack([
            occupancies,
            price_norms,
            expiry_risks,
            np.full(count, market_mean),
            np.full(count, vacancy),
        ]).astype(np.float32)
        return np.clip(obs, 0.0, 1.0)

    def _build_hub_obs(self) -> NDArray[np.float32]:
        """
        Build hub observation: (4*N + 3) vector with per-landlord features + market globals.

        Layout: [occ_0, price_0, expiry_0, rev_0, ..., vacancy, mean_price, total_rev]
        """
        assert self._last_result is not None
        result = self._last_result
        N = self._config.num_landlords
        units = self._config.units_per_landlord

        obs = np.zeros(4 * N + 3, dtype=np.float32)

        # Strided assignment: all N landlord features at once
        obs[0:4*N:4] = result.occupancy
        obs[1:4*N:4] = log_price_obs(self._prices, self._price_norm)
        obs[2:4*N:4] = (
            self._cached_expiring_leases / (result.occupancy * units + 1.0)
        )
        obs[3:4*N:4] = result.revenue / self._revenue_norm

        obs[4 * N + 0] = result.vacancies / self._config.num_tenants
        obs[4 * N + 1] = float(log_price_obs(np.mean(self._prices), self._price_norm))
        obs[4 * N + 2] = float(np.sum(result.revenue)) / (self._revenue_norm * N)

        return np.clip(obs, 0.0, 1.0)
