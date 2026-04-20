"""
HousingEnvCore mixin — shared state, reset, physics, and observation builders.

Factored out of the 5 environment files to eliminate duplicated init, reset,
step, and observation logic.  Framework-agnostic (works with both PettingZoo
ParallelEnv and Gymnasium Env).
"""

from __future__ import annotations

from math import log
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from ..config import SimulationConfig
from ..physics.engine import PhysicsEngine, StepResult
from ._utils import sample_episode_rent, log_price_obs


class HousingEnvCore:
    """Mixin providing shared environment state, reset, physics, and obs builders."""

    # Vectorized price multipliers: -10%, -3%, hold, +3%, +10%.
    # Must stay in lock-step with agents.base.ACTION_PRICE_MULTIPLIERS.
    _MULTS = np.array([0.90, 0.97, 1.00, 1.03, 1.10])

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
        # Tracks last step's occupancy for per-step Δoccupancy reward shaping.
        self._prev_occupancy: NDArray[np.float32] = np.zeros(N, dtype=np.float32)

        # Reward / observation normalization constants. Both revenue and
        # log-obs scales are anchored on the same config.price_norm so the
        # two normalizations move together when the reference price changes.
        expected_revenue = (
            self._config.price_norm * self._config.num_tenants / N
        )
        expected_cost = self._config.marginal_cost * self._config.units_per_landlord
        self._reward_norm: float = max(abs(expected_revenue - expected_cost), 1000.0)
        self._revenue_norm: float = max(expected_revenue, 1.0)
        # log of the reference price; obs = log(price)/log(price_norm)
        self._price_norm: float = log(max(self._config.price_norm, 2.0))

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

        # Normalization constants stay fixed (set in _init_core) so the
        # value function sees a consistent reward scale across episodes.

        # Run one engine step with initial prices to get baseline metrics
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()
        # Seed the shaping baseline with the initial-step occupancy so the
        # first transition's Δoccupancy measures change from the opening state.
        self._prev_occupancy = np.array(self._last_result.occupancy, dtype=np.float32)

        return rng, episode_rent

    def _step_physics(self) -> None:
        """Run engine.step() with current prices, update caches, increment counter.

        Caller is expected to read shaping deltas (via _occupancy_shaping) BEFORE
        calling _update_shaping_baseline(), which rolls prev_occupancy forward.
        """
        assert self._engine is not None, "call reset() before step()"
        self._last_result = self._engine.step(self._prices.copy())
        self._cached_expiring_leases = self._engine.get_all_expiring_leases()
        self._step_count += 1

    def _occupancy_shaping(self, phys_idx: int) -> float:
        """Shaping term for landlord phys_idx: coef * (occupancy_now - occupancy_prev).
        Returns 0.0 when shaping is disabled (coef == 0).
        """
        coef = self._config.reward_shaping_coef
        if coef == 0.0:
            return 0.0
        assert self._last_result is not None
        delta = float(self._last_result.occupancy[phys_idx] - self._prev_occupancy[phys_idx])
        return coef * delta

    def _update_shaping_baseline(self) -> None:
        """Advance prev_occupancy to the current step. Call AFTER rewards computed."""
        if self._last_result is not None:
            self._prev_occupancy = np.array(self._last_result.occupancy, dtype=np.float32)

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

    # Per-dim obs clip bounds. Occupancy/expiry/vacancy are natural [0,1]; the
    # two log-price dims (rent, market_mean) get headroom up to 5.0 — at the
    # 1000-price anchor this covers prices up to ~1e15, so a saturated obs
    # only ever reflects a genuinely unbounded explosion, not normal play.
    _OBS_LOW = np.zeros(5, dtype=np.float32)
    _OBS_HIGH = np.array([1.0, 5.0, 1.0, 5.0, 1.0], dtype=np.float32)

    def _build_landlord_obs(self, phys_idx: int) -> NDArray[np.float32]:
        """
        Build 5-dim observation for one landlord.

        Dims: [occupancy, rent_norm, expiry_risk, market_mean_norm, vacancy]
        Price dims are log-normalized by log(price_norm); non-price dims are
        naturally bounded to [0,1].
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
        return np.clip(obs, self._OBS_LOW, self._OBS_HIGH)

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
        return np.clip(obs, self._OBS_LOW, self._OBS_HIGH)
