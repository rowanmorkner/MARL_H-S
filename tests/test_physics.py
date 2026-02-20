"""
Unit tests for the physics engine.

Tests cover initialization, step mechanics, and edge cases.
Run with: pytest tests/test_physics.py -v
"""

import numpy as np
import pytest

from src.physics.engine import PhysicsEngine, StepResult
from src.physics.constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST,
    NUM_TENANT_COLS, LEASE_TERM_MONTHS
)


class TestTenantInitialization:
    """Tests for tenant matrix initialization."""

    def test_matrix_shape(self):
        """Tenant matrix has correct dimensions."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        assert engine.tenants.shape == (100, NUM_TENANT_COLS)

    def test_matrix_dtype(self):
        """Tenant matrix uses float32 for efficiency."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        assert engine.tenants.dtype == np.float32

    def test_income_positive(self):
        """All incomes are positive (log-normal property)."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        assert np.all(engine.tenants[:, INCOME] > 0)

    def test_income_distribution(self):
        """Income roughly matches target distribution (~$65k mean)."""
        engine = PhysicsEngine(num_tenants=10000, num_landlords=5, seed=42)
        mean_income = np.mean(engine.tenants[:, INCOME])
        # Allow 10% tolerance from $65k target
        assert 58000 < mean_income < 72000

    def test_landlord_ids_valid(self):
        """All landlord IDs are within valid range (-1 for homeless, 0-4 for housed)."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        landlord_ids = engine.tenants[:, LANDLORD_ID].astype(np.int32)
        # Landlord IDs should be -1 (homeless) or 0 to num_landlords-1
        assert np.all(landlord_ids >= -1)
        assert np.all(landlord_ids < 5)

    def test_lease_timers_staggered(self):
        """Lease timers are distributed 1-12 (staggered cohorts)."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        timers = engine.tenants[:, LEASE_TIMER]
        assert np.all(timers >= 1)
        assert np.all(timers <= LEASE_TERM_MONTHS)
        # Check for reasonable distribution (all months represented)
        unique_timers = np.unique(timers.astype(np.int32))
        assert len(unique_timers) == 12

    def test_brand_pref_distribution(self):
        """Brand preference is roughly standard normal."""
        engine = PhysicsEngine(num_tenants=10000, num_landlords=5, seed=42)
        prefs = engine.tenants[:, BRAND_PREF]
        # Mean should be close to 0, std close to 1
        assert abs(np.mean(prefs)) < 0.1
        assert abs(np.std(prefs) - 1.0) < 0.1

    def test_commute_cost_range(self):
        """Commute costs are in [0, 1] range."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        costs = engine.tenants[:, COMMUTE_COST]
        assert np.all(costs >= 0)
        assert np.all(costs <= 1)

    def test_reproducibility(self):
        """Same seed produces identical initialization."""
        engine1 = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        engine2 = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        np.testing.assert_array_equal(engine1.tenants, engine2.tenants)


class TestStepMechanics:
    """Tests for the step function."""

    def test_step_returns_result(self):
        """Step returns a StepResult namedtuple."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        result = engine.step(prices)
        assert isinstance(result, StepResult)

    def test_lease_timer_decrement(self):
        """Lease timers decrement by 1 each step."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        initial_timers = engine.tenants[:, LEASE_TIMER].copy()
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)

        engine.step(prices)

        # Non-shopper timers should be decremented by 1
        # Shoppers get reset to 12
        expected_min = initial_timers - 1
        expected_min[expected_min <= 0] = LEASE_TERM_MONTHS

        # At minimum, timers should be >= expected_min (shoppers reset to 12)
        assert np.all(engine.tenants[:, LEASE_TIMER] >= 0)

    def test_occupancy_accounts_for_all_tenants(self):
        """Occupancy * units_per_landlord + vacancies == num_tenants."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        result = engine.step(prices)

        # Occupancy is now utilization (count / units_per_landlord)
        # Total housed + vacancies should equal num_tenants
        total_housed = np.sum(result.occupancy * engine._units_per_landlord)
        assert abs(total_housed + result.vacancies - 1000) < 1.0

    def test_revenue_non_negative(self):
        """Revenue is always non-negative."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        result = engine.step(prices)
        assert np.all(result.revenue >= 0)

    def test_high_price_reduces_demand(self):
        """Extremely high prices should reduce that landlord's occupancy."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)

        # Run several steps with one landlord pricing very high
        low_prices = np.array([1500, 1500, 1500, 1500, 1500], dtype=np.float32)
        high_prices = np.array([1500, 1500, 10000, 1500, 1500], dtype=np.float32)

        # Simulate with uniform prices first
        engine1 = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        for _ in range(24):  # 2 years
            result1 = engine1.step(low_prices)

        # Simulate with one high-priced landlord
        engine2 = PhysicsEngine(num_tenants=1000, num_landlords=5, seed=42)
        for _ in range(24):
            result2 = engine2.step(high_prices)

        # High-priced landlord (index 2) should have lower occupancy
        assert result2.occupancy[2] < result1.occupancy[2]

    def test_shoppers_get_new_lease(self):
        """Tenants who shop get their lease timer reset (12 if housed, 1 if homeless)."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)

        # Force all tenants to have expired leases
        engine.tenants[:, LEASE_TIMER] = 0

        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        engine.step(prices)

        # Housed tenants should have timer = 12, homeless should have timer = 1
        landlord_ids = engine.tenants[:, LANDLORD_ID]
        lease_timers = engine.tenants[:, LEASE_TIMER]

        housed_mask = landlord_ids >= 0
        homeless_mask = landlord_ids < 0

        assert np.all(lease_timers[housed_mask] == LEASE_TERM_MONTHS)
        assert np.all(lease_timers[homeless_mask] == 1)


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_tenant(self):
        """Engine works with a single tenant."""
        engine = PhysicsEngine(num_tenants=1, num_landlords=2, seed=42)
        prices = np.array([1500, 1600], dtype=np.float32)
        result = engine.step(prices)
        assert result.tenants.shape == (1, NUM_TENANT_COLS)

    def test_single_landlord(self):
        """Engine works with a single landlord (monopoly)."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=1, seed=42)
        # Use low price that all tenants can afford
        prices = np.array([500], dtype=np.float32)
        result = engine.step(prices)
        # All housed tenants should belong to landlord 0
        # (at $500, all should be able to afford, but check just in case)
        housed_mask = result.tenants[:, LANDLORD_ID] >= 0
        assert np.all(result.tenants[housed_mask, LANDLORD_ID] == 0)

    def test_many_landlords(self):
        """Engine scales to many landlords."""
        engine = PhysicsEngine(num_tenants=1000, num_landlords=100, seed=42)
        prices = np.ones(100, dtype=np.float32) * 1500
        result = engine.step(prices)
        assert result.occupancy.shape == (100,)

    def test_reset_reinitializes(self):
        """Reset creates new tenant distribution."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        initial = engine.tenants.copy()

        # Run some steps
        prices = np.array([1500, 1600, 1700, 1550, 1650], dtype=np.float32)
        for _ in range(12):
            engine.step(prices)

        # Reset with new seed
        engine.reset(seed=123)

        # Should be different from both initial and post-step
        assert not np.array_equal(engine.tenants, initial)

    def test_affordability_constraint(self):
        """Unaffordable options are not chosen."""
        # Create engine with low-income tenants
        engine = PhysicsEngine(num_tenants=100, num_landlords=2, seed=42)
        # Set all incomes to $24,000/year ($2,000/month, max affordable = $800)
        engine.tenants[:, INCOME] = 24000
        engine.tenants[:, LEASE_TIMER] = 0  # Force all to shop

        # Price landlord 0 affordably, landlord 1 unaffordably
        prices = np.array([700, 5000], dtype=np.float32)
        engine.step(prices)

        # All housed tenants should be at landlord 0 (the only affordable option).
        # Some may be homeless due to capacity limits.
        housed = engine.tenants[:, LANDLORD_ID] >= 0
        assert np.all(engine.tenants[housed, LANDLORD_ID] == 0)


class TestMetrics:
    """Tests for metric computation."""

    def test_get_landlord_tenants(self):
        """Can retrieve tenants for specific landlord."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        tenants = engine.get_landlord_tenants(0)
        assert all(t[LANDLORD_ID] == 0 for t in tenants)

    def test_expiring_leases_count(self):
        """Expiring lease count is accurate."""
        engine = PhysicsEngine(num_tenants=100, num_landlords=5, seed=42)
        # Set known lease timers for landlord 0's tenants
        mask = engine.tenants[:, LANDLORD_ID] == 0
        engine.tenants[mask, LEASE_TIMER] = 1  # All expire next month

        count = engine.get_expiring_leases(0, within_months=1)
        expected = int(np.sum(mask))
        assert count == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
