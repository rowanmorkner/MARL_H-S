"""
Hub Agent wrapper for trained SB3 PPO models.

Provides a clean interface for the Hub's trained policy, analogous to
RLAgent for landlords. Also includes RandomHubAgent as a baseline.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray
from stable_baselines3 import PPO


class HubAgent:
  """
  Wrapper for the Hub's trained PPO policy.

  Loads a trained SB3 model and exposes a simple recommend() interface
  for use as a hub_policy callable in HubSpokeHousingMarketEnv.
  """

  def __init__(
    self,
    model_path: str,
    num_landlords: int,
    deterministic: bool = True,
  ):
    """
    Initialize the Hub agent with a pre-trained model.

    Args:
      model_path: Path to saved SB3 PPO model (.zip file).
      num_landlords: Number of landlords (determines action space size).
      deterministic: If True, pick argmax actions; if False, sample
                     from the policy distribution.
    """
    self._model = PPO.load(model_path, device="cpu")
    self._num_landlords = num_landlords
    self._deterministic = deterministic

  def recommend(self, hub_obs: NDArray[np.float32]) -> NDArray[np.int64]:
    """
    Generate per-landlord recommendations from the Hub's observation.

    Args:
      hub_obs: Hub observation array of shape (4*N + 3,).

    Returns:
      Array of N recommended actions, shape (N,), values in [0, 4].
    """
    action, _ = self._model.predict(hub_obs, deterministic=self._deterministic)
    # SB3 returns action matching the MultiDiscrete space shape
    return np.asarray(action, dtype=np.int64)

  def save(self, path: str) -> None:
    """Save the underlying PPO model to disk."""
    self._model.save(path)

  @classmethod
  def load(cls, path: str, num_landlords: int, deterministic: bool = True) -> "HubAgent":
    """
    Load a HubAgent from a saved model.

    Args:
      path: Path to saved SB3 PPO model (.zip file).
      num_landlords: Number of landlords.
      deterministic: Whether to use deterministic predictions.

    Returns:
      Loaded HubAgent instance.
    """
    return cls(
      model_path=path,
      num_landlords=num_landlords,
      deterministic=deterministic,
    )


class RandomHubAgent:
  """
  Baseline Hub agent that outputs uniformly random recommendations.

  Useful for measuring the value of a trained Hub — compare Hub agent
  performance against this random baseline.
  """

  def __init__(
    self,
    num_landlords: int,
    seed: Optional[int] = None,
  ):
    """
    Initialize the random Hub agent.

    Args:
      num_landlords: Number of landlords (determines output size).
      seed: Random seed for reproducibility.
    """
    self._num_landlords = num_landlords
    self._rng = np.random.default_rng(seed)

  def recommend(self, hub_obs: NDArray[np.float32]) -> NDArray[np.int64]:
    """
    Generate uniformly random per-landlord recommendations.

    Args:
      hub_obs: Hub observation (ignored, random agent doesn't use it).

    Returns:
      Array of N random actions, shape (N,), values in [0, 4].
    """
    return self._rng.integers(0, 5, size=self._num_landlords).astype(np.int64)

  def save(self, path: str) -> None:
    """No-op for random agent (nothing to save)."""
    pass

  @classmethod
  def load(cls, path: str, num_landlords: int) -> "RandomHubAgent":
    """Create a new RandomHubAgent (ignores path, nothing to load)."""
    return cls(num_landlords=num_landlords)
