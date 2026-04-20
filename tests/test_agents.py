"""
Unit tests for baseline agents.

Run with: pytest tests/test_agents.py -v
"""

import numpy as np
import pytest

from src.agents import BaseAgent, OccupancyRuleAgent
from src.agents.base import ACTION_PRICE_MULTIPLIERS, NUM_ACTIONS


class TestBaseAgent:
    """Tests for BaseAgent interface and utilities."""

    def test_action_multipliers_count(self):
        """There should be exactly 5 actions."""
        assert NUM_ACTIONS == 5
        assert len(ACTION_PRICE_MULTIPLIERS) == 5

    def test_action_multipliers_values(self):
        """Action multipliers match the spec."""
        assert ACTION_PRICE_MULTIPLIERS[0] == 0.90  # Panic Cut:       -10%
        assert ACTION_PRICE_MULTIPLIERS[1] == 0.97  # Small Cut:        -3%
        assert ACTION_PRICE_MULTIPLIERS[2] == 1.00  # Hold:              0%
        assert ACTION_PRICE_MULTIPLIERS[3] == 1.03  # Small Hike:       +3%
        assert ACTION_PRICE_MULTIPLIERS[4] == 1.10  # Aggressive Hike: +10%

    def test_apply_action_hold(self):
        """Action 2 (Hold) keeps price unchanged."""
        agent = OccupancyRuleAgent(landlord_id=0, initial_price=1500.0)
        agent.apply_action(2)
        assert agent.get_price() == 1500.0

    def test_apply_action_hike(self):
        """Action 4 increases price by 10%."""
        agent = OccupancyRuleAgent(landlord_id=0, initial_price=1000.0)
        agent.apply_action(4)
        assert agent.get_price() == pytest.approx(1100.0)

    def test_apply_action_cut(self):
        """Action 0 decreases price by 10%."""
        agent = OccupancyRuleAgent(landlord_id=0, initial_price=1000.0)
        agent.apply_action(0)
        assert agent.get_price() == pytest.approx(900.0)

    def test_invalid_action_raises(self):
        """Invalid action raises ValueError."""
        agent = OccupancyRuleAgent(landlord_id=0, initial_price=1500.0)
        with pytest.raises(ValueError):
            agent.apply_action(5)
        with pytest.raises(ValueError):
            agent.apply_action(-1)

    def test_reset(self):
        """Reset restores initial price."""
        agent = OccupancyRuleAgent(landlord_id=0, initial_price=1500.0)
        agent.apply_action(4)  # Hike
        agent.apply_action(4)  # Hike
        assert agent.get_price() != 1500.0
        agent.reset(initial_price=1500.0)
        assert agent.get_price() == 1500.0

    def test_repr(self):
        """Agent has readable repr."""
        agent = OccupancyRuleAgent(landlord_id=3, initial_price=1234.56)
        repr_str = repr(agent)
        assert "OccupancyRuleAgent" in repr_str
        assert "id=3" in repr_str
        assert "1234.56" in repr_str


class TestOccupancyRuleAgent:
    """Tests for OccupancyRuleAgent."""

    def test_cuts_price_when_low_occupancy(self):
        """Agent cuts price when occupancy is below target."""
        agent = OccupancyRuleAgent(
            landlord_id=0, initial_price=1500.0, target_occupancy=0.93,
        )
        action = agent.act(occupancy=0.05, revenue=5000, market_vacancy=0.1)
        assert action in [0, 1]

    def test_raises_price_when_high_occupancy(self):
        """Agent raises price when occupancy is above target."""
        agent = OccupancyRuleAgent(
            landlord_id=0, initial_price=1500.0, target_occupancy=0.93,
        )
        action = agent.act(occupancy=0.97, revenue=30000, market_vacancy=0.02)
        assert action in [3, 4]

    def test_holds_at_target(self):
        """Agent holds when at target occupancy."""
        agent = OccupancyRuleAgent(
            landlord_id=0, initial_price=1500.0,
            target_occupancy=0.93, panic_threshold=0.05,
        )
        action = agent.act(occupancy=0.93, revenue=18600, market_vacancy=0.07)
        assert action == 2

    def test_panic_cut_triggers(self):
        """Panic cut triggers when far below target."""
        agent = OccupancyRuleAgent(
            landlord_id=0, initial_price=1500.0,
            target_occupancy=0.93, panic_threshold=0.05,
        )
        action = agent.act(occupancy=0.05, revenue=5000, market_vacancy=0.15)
        assert action == 0

    def test_aggressive_hike_triggers(self):
        """Aggressive hike triggers when far above target."""
        agent = OccupancyRuleAgent(
            landlord_id=0, initial_price=1500.0,
            target_occupancy=0.93, panic_threshold=0.05,
        )
        action = agent.act(occupancy=1.0, revenue=35000, market_vacancy=0.01)
        assert action == 4

    def test_convergence_over_time(self):
        """Agent price converges when occupancy stays constant."""
        agent = OccupancyRuleAgent(
            landlord_id=0, initial_price=1500.0, target_occupancy=0.93,
        )
        for _ in range(50):
            action = agent.act(occupancy=0.15, revenue=15000, market_vacancy=0.07)
            agent.apply_action(action)
        assert agent.get_price() < 1500.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
