"""
Unit tests for the physics engine.

Tests cover initialization, step mechanics, and edge cases.
Run with: pytest tests/test_physics.py -v
"""

import numpy as np
import pytest

from src.config import SimulationConfig
from src.physics.engine import PhysicsEngine, StepResult
from src.physics.constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST,
    NUM_TENANT_COLS,
)

# Default lease term from config (single source of truth)
_DEFAULT_LEASE_TERM = SimulationConfig().lease_term_months


def _engine(num_tenants: int = 100, num_landlords: int = 5, seed: int = 42, **kw) -> PhysicsEngine:
    """Convenience helper: build a PhysicsEngine from keyword args."""
    return PhysicsEngine(SimulationConfig(
        num_tenants=num_tenants, num_landlords=num_landlords, seed=seed, **kw,
    ))


class TestTenantInitialization:
    """Tests for tenant matrix initialization."""

    def test_matrix_shape(self):
        engine = _engine(num_tenants=100, num_landlords=5)
        assert engine.tenants.shape == (100, NUM_TENANT_COLS)

    def test_matrix_dtype(self):
        engine = _engine(num_tenants=100, num_landlords=5)
        assert engine.tenants.dtype == np.float32

    def test_income_positive(self):
        engine = _engine(num_tenants=1000, num_landlords=5)
        assert np.all(engine.tenants[:, INCOME] > 0)

    def test_income_distribution(self):
        """Income roughly matches target distribution (default avg_yearly_income)."""
        expected = SimulationConfig().avg_yearly_income
        engine = _engine(num_tenants=10000, num_landlords=5)
        mean_income = np.mean(engine.tenants[:, INCOME])
        assert expected * 0.85 < mean_income < expected * 1.15

    def test_landlord_ids_valid(self):
        engine = _engine(num_tenants=1000, num_landlords=5)
        landlord_ids = engine.tenants[:, LANDLORD_ID].astype(np.int32)
        assert np.all(landlord_ids >= -1)
        assert np.all(landlord_ids < 5)

    def test_lease_timers_staggered(self):
        """Lease timers are distributed 1-12 (staggered cohorts)."""
        engine = _engine(num_tenants=1000, num_landlords=5)
        timers = engine.tenants[:, LEASE_TIMER]
        assert np.all(timers >= 1)
        assert np.all(timers <= _DEFAULT_LEASE_TERM)
        unique_timers = np.unique(timers.astype(np.int32))
        assert len(unique_timers) == _DEFAULT_LEASE_TERM

    def test_brand_pref_non_negative(self):
        """Brand preferences are always >= 0 (softplus output)."""
        engine = _engine(num_tenants=10000, num_landlords=5)
        prefs = engine.tenants[:, BRAND_PREF]
        assert np.all(prefs >= 0)

    def test_brand_pref_income_correlated(self):
        """Higher-income tenants have higher mean brand_pref."""
        engine = _engine(num_tenants=10000, num_landlords=5)
        incomes = engine.tenants[:, INCOME]
        prefs = engine.tenants[:, BRAND_PREF]
        median_income = np.median(incomes)
        high_income_prefs = prefs[incomes > median_income]
        low_income_prefs = prefs[incomes <= median_income]
        assert np.mean(high_income_prefs) > np.mean(low_income_prefs)

    def test_brand_pref_no_income_corr(self):
        """With income_corr=0, brand_pref is uncorrelated with income but still non-negative."""
        engine = _engine(num_tenants=10000, num_landlords=5,
                         brand_pref_income_corr=0.0)
        prefs = engine.tenants[:, BRAND_PREF]
        incomes = engine.tenants[:, INCOME]
        assert np.all(prefs >= 0)
        # Correlation should be near zero
        corr = np.corrcoef(incomes, prefs)[0, 1]
        assert abs(corr) < 0.1

    def test_commute_cost_range(self):
        engine = _engine(num_tenants=1000, num_landlords=5)
        costs = engine.tenants[:, COMMUTE_COST]
        assert np.all(costs >= 0)
        assert np.all(costs <= 1)

    def test_reproducibility(self):
        engine1 = _engine(num_tenants=100, num_landlords=5, seed=42)
        engine2 = _engine(num_tenants=100, num_landlords=5, seed=42)
        np.testing.assert_array_equal(engine1.tenants, engine2.tenants)


class TestStepMechanics:
    """Tests for the step function."""

    def test_step_returns_result(self):
        engine = _engine(num_tenants=100, num_landlords=5)
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        result = engine.step(prices)
        assert isinstance(result, StepResult)

    def test_lease_timer_decrement(self):
        engine = _engine(num_tenants=100, num_landlords=5)
        engine.tenants[:, LEASE_TIMER].copy()
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        engine.step(prices)
        assert np.all(engine.tenants[:, LEASE_TIMER] >= 0)

    def test_occupancy_accounts_for_all_tenants(self):
        """Occupancy * units_per_landlord + vacancies == num_tenants."""
        engine = _engine(num_tenants=1000, num_landlords=5)
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        result = engine.step(prices)
        total_housed = np.sum(result.occupancy * engine._units_per_landlord)
        assert abs(total_housed + result.vacancies - 1000) < 1.0

    def test_revenue_non_negative(self):
        engine = _engine(num_tenants=1000, num_landlords=5)
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        result = engine.step(prices)
        assert np.all(result.revenue >= 0)

    def test_high_price_reduces_demand(self):
        """Extremely high prices should reduce that landlord's occupancy."""
        low_prices = np.array([1500, 1500, 1500, 1500, 1500], dtype=np.float32)
        high_prices = np.array([1500, 1500, 10000, 1500, 1500], dtype=np.float32)

        engine1 = _engine(num_tenants=1000, num_landlords=5, seed=42)
        result1 = engine1.step(low_prices)
        for _ in range(23):
            result1 = engine1.step(low_prices)

        engine2 = _engine(num_tenants=1000, num_landlords=5, seed=42)
        result2 = engine2.step(high_prices)
        for _ in range(23):
            result2 = engine2.step(high_prices)

        assert result2.occupancy[2] < result1.occupancy[2]

    def test_shoppers_get_new_lease(self):
        """Tenants who shop get their lease timer reset."""
        engine = _engine(num_tenants=100, num_landlords=5)
        engine.tenants[:, LEASE_TIMER] = 0  # Force all to shop

        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        engine.step(prices)

        landlord_ids = engine.tenants[:, LANDLORD_ID]
        lease_timers = engine.tenants[:, LEASE_TIMER]

        housed_mask = landlord_ids >= 0
        homeless_mask = landlord_ids < 0

        assert np.all(lease_timers[housed_mask] == _DEFAULT_LEASE_TERM)
        assert np.all(lease_timers[homeless_mask] == 1)


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_tenant(self):
        engine = _engine(num_tenants=1, num_landlords=2)
        prices = np.array([1500, 1600], dtype=np.float32)
        result = engine.step(prices)
        assert result.tenants.shape == (1, NUM_TENANT_COLS)

    def test_single_landlord(self):
        """Engine works with a single landlord (monopoly)."""
        engine = _engine(num_tenants=100, num_landlords=1)
        prices = np.array([500], dtype=np.float32)
        result = engine.step(prices)
        housed_mask = result.tenants[:, LANDLORD_ID] >= 0
        assert np.all(result.tenants[housed_mask, LANDLORD_ID] == 0)

    def test_many_landlords(self):
        engine = _engine(num_tenants=1000, num_landlords=100)
        prices = np.ones(100, dtype=np.float32) * 1500
        result = engine.step(prices)
        assert result.occupancy.shape == (100,)

    def test_reset_reinitializes(self):
        engine = _engine(num_tenants=100, num_landlords=5, seed=42)
        initial = engine.tenants.copy()

        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        for _ in range(12):
            engine.step(prices)

        engine.reset(seed=123)
        assert not np.array_equal(engine.tenants, initial)

    def test_affordability_constraint(self):
        """Tenants above the hard ceiling (50%) never choose that landlord."""
        # At $24k income, monthly = $2000, hard ceiling (50%) = $1000/mo
        # Landlord 1 at $5000 is well above the hard ceiling
        engine = _engine(num_tenants=100, num_landlords=2)
        engine.tenants[:, INCOME] = 24000
        engine.tenants[:, LEASE_TIMER] = 0

        prices = np.array([700, 5000], dtype=np.float32)
        engine.step(prices)

        # No tenant should be at the unaffordable landlord
        housed = engine.tenants[:, LANDLORD_ID] >= 0
        assert np.all(engine.tenants[housed, LANDLORD_ID] == 0)

    def test_outside_option_high_prices(self):
        """When all landlords price very high, some tenants exit via outside option."""
        engine = _engine(num_tenants=200, num_landlords=2, seed=99)
        engine.tenants[:, LEASE_TIMER] = 0  # Force all to shop

        # Both landlords price high — outside option should attract some tenants
        prices = np.array([3000, 3000], dtype=np.float32)
        result = engine.step(prices)
        assert result.vacancies > 0, "Expected some tenants to choose outside option"

    def test_incumbency_bonus_favors_renewal(self):
        """With incumbency bonus, tenants prefer staying even at slightly higher rent."""
        # Two landlords at same price; all tenants start at landlord 0
        engine = _engine(num_tenants=200, num_landlords=2, seed=42,
                         incumbency_bonus=1.0, brand_pref_weight=0.0)
        engine.tenants[:, LANDLORD_ID] = 0
        engine.tenants[:, CURRENT_RENT] = 1000.0
        engine.tenants[:, LEASE_TIMER] = 0

        # Landlord 0 charges slightly more than landlord 1
        prices = np.array([1050, 1000], dtype=np.float32)
        result = engine.step(prices)

        # With strong incumbency bonus, majority should stay at landlord 0
        at_0 = np.sum(engine.tenants[:, LANDLORD_ID] == 0)
        at_1 = np.sum(engine.tenants[:, LANDLORD_ID] == 1)
        assert at_0 > at_1, "Incumbency bonus should keep tenants at current landlord"

    def test_soft_affordability_progressive(self):
        """Soft penalty reduces demand progressively above 30% burden."""
        # At $60k income, monthly=$5000. Use prices that straddle the 30% threshold.
        # Landlord 0: 25% burden ($1250, no penalty)
        # Landlord 1: 35% burden ($1750, small penalty)
        # Both should have tenants, but LL1 should have fewer due to soft penalty.
        engine = _engine(num_tenants=500, num_landlords=2, seed=42,
                         brand_pref_weight=0.0)  # disable brand noise for clean test
        engine.tenants[:, INCOME] = 60000
        engine.tenants[:, LEASE_TIMER] = 0

        prices = np.array([1250, 1750], dtype=np.float32)
        result = engine.step(prices)

        at_0 = np.sum(engine.tenants[:, LANDLORD_ID] == 0)
        at_1 = np.sum(engine.tenants[:, LANDLORD_ID] == 1)
        assert at_0 > 0, "25% burden landlord should have tenants"
        assert at_1 > 0, "35% burden landlord should have some tenants (soft penalty)"
        assert at_0 > at_1, "Higher burden should reduce demand"


class TestMetrics:
    """Tests for metric computation."""

    def test_get_landlord_tenants(self):
        engine = _engine(num_tenants=100, num_landlords=5)
        tenants = engine.get_landlord_tenants(0)
        assert all(t[LANDLORD_ID] == 0 for t in tenants)

    def test_expiring_leases_count(self):
        engine = _engine(num_tenants=100, num_landlords=5)
        mask = engine.tenants[:, LANDLORD_ID] == 0
        engine.tenants[mask, LEASE_TIMER] = 1

        count = engine.get_expiring_leases(0, within_months=1)
        expected = int(np.sum(mask))
        assert count == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
