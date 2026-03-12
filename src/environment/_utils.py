"""Shared utilities for environment modules (avoids circular imports with __init__.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ..config import SimulationConfig


def sample_episode_rent(rng: np.random.Generator, config: SimulationConfig) -> float:
    """Sample episode rent from log-uniform distribution over config.initial_rent_range."""
    lo, hi = config.initial_rent_range
    if lo >= hi:
        return lo  # degenerate range → deterministic
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def log_price_obs(
    prices: float | NDArray[np.float32], log_ceiling: float
) -> float | NDArray[np.float32]:
    """Normalize price(s) to [0, 1] via log transform: log(max(price, 1)) / log(price_ceiling)."""
    return np.log(np.maximum(prices, 1.0)) / log_ceiling
