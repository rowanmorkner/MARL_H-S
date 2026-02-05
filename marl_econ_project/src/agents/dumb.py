"""
Dumb baseline agents for physics engine validation.

These agents use simple heuristics or random behavior to establish
baseline performance and verify the market reaches sensible equilibria.
"""

from typing import Optional
import numpy as np
from numpy.random import Generator

from .base import BaseAgent, NUM_ACTIONS


class RandomAgent(BaseAgent):
    """
    Randomly selects from the 5 discrete actions each step.

    Purpose: Baseline for "no intelligence" behavior.
    Expected outcome: Prices should drift randomly, occupancy unstable.
    """

    __slots__ = ("_rng",)

    def __init__(
        self,
        landlord_id: int,
        initial_price: float,
        seed: Optional[int] = None,
        **kwargs,
    ):
        """
        Initialize RandomAgent.

        Args:
            landlord_id: Unique identifier for this landlord
            initial_price: Starting monthly rent price
            seed: Random seed for reproducibility
            **kwargs: Passed to BaseAgent (price_floor, price_ceiling)
        """
        super().__init__(landlord_id, initial_price, **kwargs)
        self._rng: Generator = np.random.default_rng(seed)

    def act(
        self,
        occupancy: float,
        revenue: float,
        market_vacancy: float,
    ) -> int:
        """Select a random action (uniform distribution over 0-4)."""
        return int(self._rng.integers(0, NUM_ACTIONS))


class FixedPriceAgent(BaseAgent):
    """
    Always holds price constant (action = 2).

    Purpose: Test market response to static pricing.
    Expected outcome: Stable occupancy at equilibrium for that price point.
    """

    def act(
        self,
        occupancy: float,
        revenue: float,
        market_vacancy: float,
    ) -> int:
        """Always return action 2 (Hold)."""
        return 2  # Hold


class OccupancyRuleAgent(BaseAgent):
    """
    Simple heuristic based on occupancy threshold.

    Decision logic:
    - If occupancy < target: cut price (action 1 or 0)
    - If occupancy > target: raise price (action 3 or 4)
    - Otherwise: hold (action 2)

    Purpose: Test that the market reaches equilibrium.
    Expected outcome: Prices should stabilize, occupancy converges to target.
    """

    __slots__ = ("_target_occupancy", "_panic_threshold", "_num_landlords")

    def __init__(
        self,
        landlord_id: int,
        initial_price: float,
        target_occupancy: float = 0.93,
        panic_threshold: float = 0.05,
        num_landlords: int = 5,
        **kwargs,
    ):
        """
        Initialize OccupancyRuleAgent.

        Args:
            landlord_id: Unique identifier for this landlord
            initial_price: Starting monthly rent price
            target_occupancy: Target occupancy rate (default 93% = 7% vacancy)
            panic_threshold: How far below target to trigger panic cut/hike
            num_landlords: Total number of landlords in market (for share calc)
            **kwargs: Passed to BaseAgent (price_floor, price_ceiling)
        """
        super().__init__(landlord_id, initial_price, **kwargs)
        self._target_occupancy = target_occupancy
        self._panic_threshold = panic_threshold
        self._num_landlords = num_landlords

    def act(
        self,
        occupancy: float,
        revenue: float,
        market_vacancy: float,
    ) -> int:
        """
        Select action based on occupancy relative to target.

        The agent compares its share of the market to the expected equal share
        (target_occupancy / num_landlords). This assumes all landlords target
        equal market share.

        Returns:
            0: Panic Cut (-5%) if occupancy way below target share
            1: Small Cut (-1%) if occupancy below target share
            2: Hold (0%) if at target share
            3: Small Hike (+1%) if occupancy above target share
            4: Aggressive Hike (+5%) if occupancy way above target share
        """
        # Expected share: target market occupancy divided equally among landlords
        # e.g., 93% market occupancy / 5 landlords = 18.6% per landlord
        target_share = self._target_occupancy / self._num_landlords

        # Deviation: positive = we have more than target share
        deviation = occupancy - target_share

        if deviation < -self._panic_threshold:
            # Way below target - panic cut
            return 0  # -5%
        elif deviation < 0:
            # Below target - small cut
            return 1  # -1%
        elif deviation > self._panic_threshold:
            # Way above target - aggressive hike
            return 4  # +5%
        elif deviation > 0:
            # Above target - small hike
            return 3  # +1%
        else:
            # At target - hold
            return 2  # 0%
