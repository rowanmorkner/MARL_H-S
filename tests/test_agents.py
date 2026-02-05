"""
Unit tests for baseline agents.

Run with: pytest tests/test_agents.py -v
"""

import numpy as np
import pytest

from src.agents import BaseAgent, RandomAgent, FixedPriceAgent, OccupancyRuleAgent
from src.agents.base import ACTION_PRICE_MULTIPLIERS, NUM_ACTIONS


class TestBaseAgent:
    """Tests for BaseAgent interface and utilities."""

    def test_action_multipliers_count(self):
        """There should be exactly 5 actions."""
        assert NUM_ACTIONS == 5
        assert len(ACTION_PRICE_MULTIPLIERS) == 5

    def test_action_multipliers_values(self):
        """Action multipliers match the spec."""
        assert ACTION_PRICE_MULTIPLIERS[0] == 0.95  # Panic Cut: -5%
        assert ACTION_PRICE_MULTIPLIERS[1] == 0.99  # Small Cut: -1%
        assert ACTION_PRICE_MULTIPLIERS[2] == 1.00  # Hold: 0%
        assert ACTION_PRICE_MULTIPLIERS[3] == 1.01  # Small Hike: +1%
        assert ACTION_PRICE_MULTIPLIERS[4] == 1.05  # Aggressive Hike: +5%

    def test_apply_action_hold(self):
        """Action 2 (Hold) keeps price unchanged."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=1500.0)
        agent.apply_action(2)
        assert agent.get_price() == 1500.0

    def test_apply_action_hike(self):
        """Action 4 increases price by 5%."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=1000.0)
        agent.apply_action(4)
        assert agent.get_price() == pytest.approx(1050.0)

    def test_apply_action_cut(self):
        """Action 0 decreases price by 5%."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=1000.0)
        agent.apply_action(0)
        assert agent.get_price() == pytest.approx(950.0)

    def test_price_floor_enforced(self):
        """Price cannot go below floor."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=520.0, price_floor=500.0)
        # Multiple cuts should hit the floor
        for _ in range(10):
            agent.apply_action(0)  # -5% each time
        assert agent.get_price() == 500.0

    def test_price_ceiling_enforced(self):
        """Price cannot exceed ceiling."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=4800.0, price_ceiling=5000.0)
        # Multiple hikes should hit the ceiling
        for _ in range(10):
            agent.apply_action(4)  # +5% each time
        assert agent.get_price() == 5000.0

    def test_invalid_action_raises(self):
        """Invalid action raises ValueError."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=1500.0)
        with pytest.raises(ValueError):
            agent.apply_action(5)
        with pytest.raises(ValueError):
            agent.apply_action(-1)

    def test_reset(self):
        """Reset restores initial price."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=1500.0)
        agent.apply_action(4)  # Hike
        agent.apply_action(4)  # Hike
        assert agent.get_price() != 1500.0
        agent.reset(initial_price=1500.0)
        assert agent.get_price() == 1500.0

    def test_repr(self):
        """Agent has readable repr."""
        agent = FixedPriceAgent(landlord_id=3, initial_price=1234.56)
        repr_str = repr(agent)
        assert "FixedPriceAgent" in repr_str
        assert "id=3" in repr_str
        assert "1234.56" in repr_str


class TestRandomAgent:
    """Tests for RandomAgent."""

    def test_actions_in_valid_range(self):
        """All actions are in [0, 4]."""
        agent = RandomAgent(landlord_id=0, initial_price=1500.0, seed=42)
        actions = [
            agent.act(occupancy=0.2, revenue=10000, market_vacancy=0.05)
            for _ in range(100)
        ]
        assert all(0 <= a < NUM_ACTIONS for a in actions)

    def test_random_distribution(self):
        """Actions are roughly uniformly distributed."""
        agent = RandomAgent(landlord_id=0, initial_price=1500.0, seed=42)
        actions = [
            agent.act(occupancy=0.2, revenue=10000, market_vacancy=0.05)
            for _ in range(1000)
        ]
        counts = np.bincount(actions, minlength=5)
        # Each action should appear ~200 times (20%), allow 10% tolerance
        assert all(100 < c < 300 for c in counts)

    def test_reproducibility(self):
        """Same seed produces same actions."""
        agent1 = RandomAgent(landlord_id=0, initial_price=1500.0, seed=42)
        agent2 = RandomAgent(landlord_id=0, initial_price=1500.0, seed=42)

        actions1 = [agent1.act(0.2, 10000, 0.05) for _ in range(10)]
        actions2 = [agent2.act(0.2, 10000, 0.05) for _ in range(10)]

        assert actions1 == actions2

    def test_different_seeds_differ(self):
        """Different seeds produce different actions."""
        agent1 = RandomAgent(landlord_id=0, initial_price=1500.0, seed=42)
        agent2 = RandomAgent(landlord_id=0, initial_price=1500.0, seed=123)

        actions1 = [agent1.act(0.2, 10000, 0.05) for _ in range(20)]
        actions2 = [agent2.act(0.2, 10000, 0.05) for _ in range(20)]

        # Very unlikely to be identical
        assert actions1 != actions2


class TestFixedPriceAgent:
    """Tests for FixedPriceAgent."""

    def test_always_holds(self):
        """FixedPriceAgent always returns action 2 (Hold)."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=1500.0)

        # Test with various inputs
        test_cases = [
            (0.1, 5000, 0.2),   # Low occupancy
            (0.5, 50000, 0.05), # High occupancy
            (0.2, 20000, 0.1),  # Medium
        ]
        for occ, rev, vac in test_cases:
            assert agent.act(occupancy=occ, revenue=rev, market_vacancy=vac) == 2

    def test_price_stays_constant(self):
        """Price never changes over many steps."""
        agent = FixedPriceAgent(landlord_id=0, initial_price=1500.0)
        initial_price = agent.get_price()

        for _ in range(100):
            action = agent.act(occupancy=0.2, revenue=10000, market_vacancy=0.05)
            agent.apply_action(action)

        assert agent.get_price() == initial_price


class TestOccupancyRuleAgent:
    """Tests for OccupancyRuleAgent."""

    def test_cuts_price_when_low_occupancy(self):
        """Agent cuts price when occupancy is below target."""
        agent = OccupancyRuleAgent(
            landlord_id=0,
            initial_price=1500.0,
            target_occupancy=0.93,
        )
        # Very low occupancy (way below 0.93/5 = 0.186 per landlord)
        action = agent.act(occupancy=0.05, revenue=5000, market_vacancy=0.1)
        assert action in [0, 1]  # Should cut (panic or small)

    def test_raises_price_when_high_occupancy(self):
        """Agent raises price when occupancy is above target."""
        agent = OccupancyRuleAgent(
            landlord_id=0,
            initial_price=1500.0,
            target_occupancy=0.93,
        )
        # High occupancy (above 0.186 + threshold)
        action = agent.act(occupancy=0.30, revenue=30000, market_vacancy=0.02)
        assert action in [3, 4]  # Should hike (small or aggressive)

    def test_holds_at_target(self):
        """Agent holds when at target occupancy."""
        agent = OccupancyRuleAgent(
            landlord_id=0,
            initial_price=1500.0,
            target_occupancy=0.93,
            panic_threshold=0.05,
        )
        # Exactly at target (0.93/5 = 0.186)
        action = agent.act(occupancy=0.186, revenue=18600, market_vacancy=0.07)
        assert action == 2  # Should hold

    def test_panic_cut_triggers(self):
        """Panic cut triggers when far below target."""
        agent = OccupancyRuleAgent(
            landlord_id=0,
            initial_price=1500.0,
            target_occupancy=0.93,
            panic_threshold=0.05,
        )
        # Far below target (0.186 - 0.10 = 0.086)
        action = agent.act(occupancy=0.05, revenue=5000, market_vacancy=0.15)
        assert action == 0  # Panic cut

    def test_aggressive_hike_triggers(self):
        """Aggressive hike triggers when far above target."""
        agent = OccupancyRuleAgent(
            landlord_id=0,
            initial_price=1500.0,
            target_occupancy=0.93,
            panic_threshold=0.05,
        )
        # Far above target (0.186 + 0.10 = 0.286)
        action = agent.act(occupancy=0.35, revenue=35000, market_vacancy=0.01)
        assert action == 4  # Aggressive hike

    def test_convergence_over_time(self):
        """Agent price converges when occupancy stays constant."""
        agent = OccupancyRuleAgent(
            landlord_id=0,
            initial_price=1500.0,
            target_occupancy=0.93,
        )

        # Simulate with slightly low occupancy
        for _ in range(50):
            action = agent.act(occupancy=0.15, revenue=15000, market_vacancy=0.07)
            agent.apply_action(action)

        # Price should have decreased
        assert agent.get_price() < 1500.0


class TestAgentIntegration:
    """Integration tests across agent types."""

    def test_all_agents_same_interface(self):
        """All agents have the same interface."""
        agents = [
            RandomAgent(landlord_id=0, initial_price=1500.0),
            FixedPriceAgent(landlord_id=1, initial_price=1500.0),
            OccupancyRuleAgent(landlord_id=2, initial_price=1500.0),
        ]

        for agent in agents:
            # All have get_price
            price = agent.get_price()
            assert isinstance(price, float)

            # All have act
            action = agent.act(occupancy=0.2, revenue=10000, market_vacancy=0.05)
            assert isinstance(action, int)
            assert 0 <= action < NUM_ACTIONS

            # All have apply_action
            new_price = agent.apply_action(action)
            assert isinstance(new_price, float)

    def test_heterogeneous_agents(self):
        """Different agent types can coexist."""
        agents = [
            RandomAgent(landlord_id=0, initial_price=1500.0, seed=42),
            FixedPriceAgent(landlord_id=1, initial_price=1600.0),
            OccupancyRuleAgent(landlord_id=2, initial_price=1550.0),
        ]

        # Simulate 10 steps
        for _ in range(10):
            for agent in agents:
                action = agent.act(occupancy=0.2, revenue=10000, market_vacancy=0.05)
                agent.apply_action(action)

        # Each should have different prices
        prices = [a.get_price() for a in agents]
        # FixedPriceAgent should be unchanged
        assert prices[1] == 1600.0
        # Others may have changed
        # (RandomAgent is unpredictable, OccupancyRule should cut due to low occupancy)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
