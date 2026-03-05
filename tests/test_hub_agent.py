"""
Unit tests for HubAgent and RandomHubAgent.

Tests cover recommend() output shape, action range, and RandomHubAgent
distribution uniformity.

Note: HubAgent save/load round-trip requires training a model first,
so we test it with a temporary model created via SB3.

Run with: pytest tests/test_hub_agent.py -v
"""

import os
import tempfile

import numpy as np
import pytest
from gymnasium.spaces import Box, MultiDiscrete
from stable_baselines3 import PPO

from src.agents.hub_agent import HubAgent, RandomHubAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _train_dummy_hub_model(num_landlords: int, tmpdir: str) -> str:
  """
  Train a minimal PPO model with Hub-like spaces and save it.

  Returns the path to the saved model.
  """
  from gymnasium import Env

  class DummyHubEnv(Env):
    """Minimal env matching Hub's obs/action spaces for testing."""

    def __init__(self, n: int):
      super().__init__()
      self.observation_space = Box(low=0.0, high=1.0, shape=(4 * n + 3,), dtype=np.float32)
      self.action_space = MultiDiscrete([5] * n)
      self._n = n

    def reset(self, seed=None, options=None):
      return self.observation_space.sample(), {}

    def step(self, action):
      obs = self.observation_space.sample()
      return obs, 0.0, False, False, {}

  env = DummyHubEnv(num_landlords)
  model = PPO("MlpPolicy", env, n_steps=32, batch_size=16, n_epochs=1, verbose=0)
  model.learn(total_timesteps=64)

  path = os.path.join(tmpdir, "test_hub_model")
  model.save(path)
  return path


# ---------------------------------------------------------------------------
# Test: RandomHubAgent
# ---------------------------------------------------------------------------

class TestRandomHubAgent:
  """Tests for the RandomHubAgent baseline."""

  def test_recommend_shape(self):
    """recommend() returns array of shape (N,)."""
    N = 5
    agent = RandomHubAgent(num_landlords=N, seed=42)
    obs = np.zeros(4 * N + 3, dtype=np.float32)
    recs = agent.recommend(obs)

    assert recs.shape == (N,)

  def test_recommend_range(self):
    """All actions are in range [0, 4]."""
    N = 5
    agent = RandomHubAgent(num_landlords=N, seed=42)
    obs = np.zeros(4 * N + 3, dtype=np.float32)

    for _ in range(100):
      recs = agent.recommend(obs)
      assert np.all(recs >= 0)
      assert np.all(recs <= 4)

  def test_recommend_uniform_distribution(self):
    """RandomHubAgent produces approximately uniform distribution over many samples."""
    N = 1  # Single landlord for cleaner distribution test
    agent = RandomHubAgent(num_landlords=N, seed=42)
    obs = np.zeros(4 * N + 3, dtype=np.float32)

    # Collect many samples
    num_samples = 5000
    counts = np.zeros(5, dtype=int)
    for _ in range(num_samples):
      rec = agent.recommend(obs)
      counts[rec[0]] += 1

    # Each action should appear ~20% of the time (±5% tolerance)
    expected = num_samples / 5
    for action_idx in range(5):
      assert abs(counts[action_idx] - expected) < expected * 0.15, (
        f"Action {action_idx}: expected ~{expected}, got {counts[action_idx]}"
      )

  def test_reproducibility_with_seed(self):
    """Same seed produces same sequence of recommendations."""
    N = 3
    obs = np.zeros(4 * N + 3, dtype=np.float32)

    agent1 = RandomHubAgent(num_landlords=N, seed=123)
    agent2 = RandomHubAgent(num_landlords=N, seed=123)

    for _ in range(20):
      np.testing.assert_array_equal(
        agent1.recommend(obs), agent2.recommend(obs),
      )

  def test_save_is_noop(self):
    """save() is a no-op for RandomHubAgent (doesn't raise)."""
    agent = RandomHubAgent(num_landlords=3)
    with tempfile.TemporaryDirectory() as tmpdir:
      agent.save(os.path.join(tmpdir, "random_hub"))  # Should not raise


# ---------------------------------------------------------------------------
# Test: HubAgent (requires trained model)
# ---------------------------------------------------------------------------

class TestHubAgent:
  """Tests for the HubAgent wrapper around trained PPO models."""

  @pytest.fixture(scope="class")
  def trained_model_path(self, tmp_path_factory):
    """Train and save a dummy Hub model for testing."""
    tmpdir = str(tmp_path_factory.mktemp("hub_model"))
    return _train_dummy_hub_model(num_landlords=3, tmpdir=tmpdir)

  def test_recommend_shape(self, trained_model_path):
    """recommend() returns array of shape (N,)."""
    N = 3
    agent = HubAgent(model_path=trained_model_path, num_landlords=N)
    obs = np.random.rand(4 * N + 3).astype(np.float32)
    recs = agent.recommend(obs)

    assert recs.shape == (N,)

  def test_recommend_range(self, trained_model_path):
    """All actions are in range [0, 4]."""
    N = 3
    agent = HubAgent(model_path=trained_model_path, num_landlords=N)
    obs = np.random.rand(4 * N + 3).astype(np.float32)

    for _ in range(50):
      recs = agent.recommend(obs)
      assert np.all(recs >= 0)
      assert np.all(recs <= 4)

  def test_deterministic_mode(self, trained_model_path):
    """Deterministic mode produces consistent outputs for same input."""
    N = 3
    agent = HubAgent(
      model_path=trained_model_path,
      num_landlords=N,
      deterministic=True,
    )
    obs = np.random.rand(4 * N + 3).astype(np.float32)

    recs1 = agent.recommend(obs)
    recs2 = agent.recommend(obs)
    np.testing.assert_array_equal(recs1, recs2)

  def test_save_load_roundtrip(self, trained_model_path):
    """Save/load round-trip preserves model behavior."""
    N = 3
    agent = HubAgent(
      model_path=trained_model_path,
      num_landlords=N,
      deterministic=True,
    )
    obs = np.random.rand(4 * N + 3).astype(np.float32)
    original_recs = agent.recommend(obs)

    with tempfile.TemporaryDirectory() as tmpdir:
      save_path = os.path.join(tmpdir, "roundtrip_model")
      agent.save(save_path)

      loaded_agent = HubAgent.load(
        path=save_path, num_landlords=N, deterministic=True,
      )
      loaded_recs = loaded_agent.recommend(obs)

    np.testing.assert_array_equal(original_recs, loaded_recs)

  def test_load_classmethod(self, trained_model_path):
    """HubAgent.load() creates a working agent."""
    N = 3
    agent = HubAgent.load(
      path=trained_model_path,
      num_landlords=N,
      deterministic=True,
    )
    obs = np.random.rand(4 * N + 3).astype(np.float32)
    recs = agent.recommend(obs)

    assert recs.shape == (N,)
    assert np.all(recs >= 0)
    assert np.all(recs <= 4)
