"""
RL Agent wrapper for trained SB3 PPO models.

Conforms to BaseAgent so trained models plug into the existing simulation
pipeline (GUI, collect_data, analysis). Uses a set_market_state() method
to provide extra observation data that isn't part of the base act() signature.
"""

from __future__ import annotations

import numpy as np
# REVIEW(perf): Module-level import forces PyTorch to load on any `from src.agents import ...`.
# Move to __init__ body or use lazy import to avoid ~2s startup penalty for non-RL code paths.
from stable_baselines3 import PPO

from .base import BaseAgent


class RLAgent(BaseAgent):
  """
  Wraps a trained SB3 PPO model as a BaseAgent for evaluation.

  The trained model expects a 5-dim normalized observation vector:
    [my_occupancy, my_avg_rent_norm, my_expiry_risk,
     market_mean_price_norm, market_vacancy]

  Since act() only receives (occupancy, revenue, market_vacancy),
  the extra obs dims (expiry_risk, market_mean_price) must be set
  via set_market_state() before each act() call.
  """

  # Override __slots__ — need extra attrs beyond BaseAgent
  # REVIEW(bug): _price_ceiling is already declared in BaseAgent.__slots__. Re-declaring it
  # here creates a SEPARATE slot descriptor that shadows the parent's. The redundant
  # self._price_ceiling = price_ceiling assignment in __init__ writes to the child's slot
  # while BaseAgent.__init__ writes to the parent's slot — reads may hit the wrong one.
  # Remove _price_ceiling from this __slots__ tuple.
  __slots__ = (
    "_model", "_num_tenants", "_num_landlords", "_price_ceiling",
    "_last_expiry_risk", "_last_market_mean_price", "_deterministic",
  )

  def __init__(
    self,
    landlord_id: int,
    initial_price: float,
    model_path: str,
    num_tenants: int,
    num_landlords: int,
    price_ceiling: float = 5000.0,
    deterministic: bool = True,
  ):
    """
    Initialize the RL agent with a pre-trained model.

    Args:
      landlord_id: Unique identifier for this landlord.
      initial_price: Starting monthly rent price.
      model_path: Path to saved SB3 model (.zip file).
      num_tenants: Total tenants in the market (for normalization).
      num_landlords: Total landlords (for fair-share computation).
      price_ceiling: Max price bound (must match training env).
      deterministic: If True, pick argmax action; if False, sample
                     from the policy distribution (keeps exploration).
    """
    super().__init__(landlord_id, initial_price, price_ceiling=price_ceiling)
    self._model = PPO.load(model_path, device="cpu")
    self._num_tenants = num_tenants
    self._num_landlords = num_landlords
    self._price_ceiling = price_ceiling
    self._deterministic = deterministic
    # REVIEW(zen): Temporal coupling — set_market_state() MUST be called before act() each step,
    # but nothing enforces this. Stale defaults silently produce wrong observations.
    # Consider requiring these as act() parameters or using a sentinel to detect stale state.
    # These are set externally before act() via set_market_state()
    self._last_expiry_risk: float = 0.0
    self._last_market_mean_price: float = initial_price

  def set_market_state(
    self,
    expiry_risk: float,
    market_mean_price: float,
  ) -> None:
    """
    Set extra market state needed for observation construction.

    Must be called before act() each step. This avoids changing the
    BaseAgent interface while providing the RL model with full obs.

    Args:
      expiry_risk: Fraction of this agent's tenants with expiring leases.
      market_mean_price: Mean price across all landlords this step.
    """
    self._last_expiry_risk = expiry_risk
    self._last_market_mean_price = market_mean_price

  def act(
    self,
    occupancy: float,
    revenue: float,
    market_vacancy: float,
  ) -> int:
    """
    Select an action using the trained PPO model.

    Builds the 5-dim normalized observation vector matching the training
    environment and runs inference with the loaded model.

    Args:
      occupancy: Fraction of tenants at this landlord (0-1).
      revenue: Revenue from last month (used for logging, not in obs).
      market_vacancy: Overall market vacancy rate (0-1).

    Returns:
      Action index (0-4) representing price adjustment.
    """
    fair_share = 1.0 / self._num_landlords  # REVIEW(perf): Constant — cache in __init__. Also no guard for num_landlords=0.

    obs = np.array([
      occupancy / fair_share,                                # my_occupancy relative to fair share
      self._price / self._price_ceiling,                     # my_avg_rent_norm
      self._last_expiry_risk,                                # my_expiry_risk
      self._last_market_mean_price / self._price_ceiling,    # market_mean_price_norm
      market_vacancy,                                        # market_vacancy
    ], dtype=np.float32)
    obs = np.clip(obs, 0.0, 1.0)

    action, _ = self._model.predict(obs, deterministic=self._deterministic)
    return int(action)
