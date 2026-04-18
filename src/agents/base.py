"""
Agent interface and implementations for the housing market simulation.

Provides the abstract BaseAgent interface, action-space constants, and
concrete agents: RandomAgent (baseline) and OccupancyRuleAgent (heuristic).
"""

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from numpy.random import Generator


# Action space: 5 discrete price adjustments
# REVIEW(zen): dict[int, float] with sequential 0-4 keys — use a tuple for O(1) indexing
# and immutability: ACTION_PRICE_MULTIPLIERS = (0.95, 0.99, 1.00, 1.01, 1.05)
ACTION_PRICE_MULTIPLIERS: dict[int, float] = {
    0: 0.95,   # Panic Cut: -5%
    1: 0.99,   # Small Cut: -1%
    2: 1.00,   # Hold: 0%
    3: 1.01,   # Small Hike: +1%
    4: 1.05,   # Aggressive Hike: +5%
}

NUM_ACTIONS: int = 5


class BaseAgent(ABC):
    """
    Abstract base class for all pricing agents.

    Agents receive market observations and output discrete pricing actions.
    The price is tracked internally and updated based on the action.
    """

    __slots__ = ("landlord_id", "_price", "_price_floor", "_price_ceiling")

    def __init__(
        self,
        landlord_id: int,
        initial_price: float,
        price_floor: float = 500.0,
        price_ceiling: float = 5000.0,
    ):
        self.landlord_id = landlord_id
        self._price = initial_price
        self._price_floor = price_floor
        self._price_ceiling = price_ceiling

    @abstractmethod
    def act(
        self,
        occupancy: float,
        revenue: float,
        market_vacancy: float,
    ) -> int:
        """
        Select an action based on current market state.

        Returns:
            Action index (0-4) representing price adjustment.
        """
        raise NotImplementedError

    def get_price(self) -> float:
        """Return the current price."""
        return self._price

    def apply_action(self, action: int) -> float:
        """Apply an action to update the price. Returns new price."""
        if action not in ACTION_PRICE_MULTIPLIERS:
            raise ValueError(f"Invalid action: {action}. Must be 0-4.")

        multiplier = ACTION_PRICE_MULTIPLIERS[action]
        new_price = self._price * multiplier
        self._price = float(np.clip(new_price, self._price_floor, self._price_ceiling))  # REVIEW(perf): np.clip on a scalar — use max(min(...)) for ~10x faster.
        return self._price

    # REVIEW(zen): "Errors should never pass silently." reset() with no args is a silent no-op.
    # Consider requiring initial_price or resetting to the constructor's initial_price.
    def reset(self, initial_price: Optional[float] = None) -> None:
        """Reset the agent to initial state."""
        if initial_price is not None:
            self._price = initial_price

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.landlord_id}, price={self._price:.2f})"


# ---------------------------------------------------------------------------
# Concrete agents
# ---------------------------------------------------------------------------


class RandomAgent(BaseAgent):
    """Uniformly samples from the 5 discrete actions each step (baseline)."""

    __slots__ = ("_rng",)

    def __init__(
        self,
        landlord_id: int,
        initial_price: float,
        seed: Optional[int] = None,
        **kwargs: float,
    ):
        super().__init__(landlord_id, initial_price, **kwargs)
        self._rng: Generator = np.random.default_rng(seed)

    def act(self, occupancy: float, revenue: float, market_vacancy: float) -> int:
        return int(self._rng.integers(0, NUM_ACTIONS))


class OccupancyRuleAgent(BaseAgent):
    """
    Heuristic agent that adjusts price based on occupancy vs target share.

    - occupancy < target → cut price
    - occupancy > target → raise price
    - at target → hold
    """

    __slots__ = ("_target_occupancy", "_panic_threshold")

    def __init__(
        self,
        landlord_id: int,
        initial_price: float,
        target_occupancy: float = 0.93,
        panic_threshold: float = 0.05,
        **kwargs: float,
    ):
        super().__init__(landlord_id, initial_price, **kwargs)
        self._target_occupancy = target_occupancy
        self._panic_threshold = panic_threshold

    def act(self, occupancy: float, revenue: float, market_vacancy: float) -> int:
        # occupancy is per-landlord utilization (0-1), compare directly to target
        deviation = occupancy - self._target_occupancy

        # Dead zone of ±3% around target to absorb stochastic noise,
        # especially with small portfolios (high N) where a single
        # tenant moving causes large occupancy swings.
        hold_band = 0.03

        if deviation < -self._panic_threshold:
            return 0  # Panic Cut: -5%
        elif deviation < -hold_band:
            return 1  # Small Cut: -1%
        elif deviation > self._panic_threshold:
            return 4  # Aggressive Hike: +5%
        elif deviation > hold_band:
            return 3  # Small Hike: +1%
        else:
            return 2  # Hold: 0%
