"""
Base agent interface for the housing market simulation.

All agents (dumb baselines and RL agents) inherit from this interface.
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


# Action space: 5 discrete price adjustments
# Mapping matches the README spec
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
        """
        Initialize the agent.

        Args:
            landlord_id: Unique identifier for this landlord
            initial_price: Starting monthly rent price
            price_floor: Minimum allowed price (prevents negative prices)
            price_ceiling: Maximum allowed price (sanity bound)
        """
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

        Args:
            occupancy: Fraction of tenants at this landlord (0-1)
            revenue: Revenue from last month
            market_vacancy: Overall market vacancy rate (0-1)

        Returns:
            Action index (0-4) representing price adjustment
        """
        raise NotImplementedError

    def get_price(self) -> float:
        """Return the current price."""
        return self._price

    def apply_action(self, action: int) -> float:
        """
        Apply an action to update the price.

        Args:
            action: Action index (0-4)

        Returns:
            New price after adjustment
        """
        if action not in ACTION_PRICE_MULTIPLIERS:
            raise ValueError(f"Invalid action: {action}. Must be 0-4.")

        multiplier = ACTION_PRICE_MULTIPLIERS[action]
        new_price = self._price * multiplier

        # Clamp to bounds
        self._price = np.clip(new_price, self._price_floor, self._price_ceiling)

        return self._price

    def reset(self, initial_price: Optional[float] = None) -> None:
        """
        Reset the agent to initial state.

        Args:
            initial_price: New starting price (uses original if None)
        """
        if initial_price is not None:
            self._price = initial_price

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.landlord_id}, price={self._price:.2f})"
