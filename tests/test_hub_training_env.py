"""
Unit tests for the HubTrainingEnv.

Tests cover observation/action spaces, frozen landlord policy integration,
hub reward computation, and episode termination.

Run with: pytest tests/test_hub_training_env.py -v
"""

import numpy as np
import pytest

from src.config import SimulationConfig
from src.environment.hub_training_env import HubTrainingEnv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_config(**kw) -> SimulationConfig:
  """Build a SimulationConfig with small defaults for fast tests."""
  defaults = dict(num_tenants=50, num_landlords=3, num_steps=12, seed=42)
  defaults.update(kw)
  return SimulationConfig(**defaults)


def _always_hold_policy(agent_name: str, obs: np.ndarray) -> int:
  """Frozen landlord policy that always holds (action 2)."""
  return 2


def _always_hike_policy(agent_name: str, obs: np.ndarray) -> int:
  """Frozen landlord policy that always hikes aggressively (action 4)."""
  return 4


# ---------------------------------------------------------------------------
# Test: Spaces
# ---------------------------------------------------------------------------

class TestSpaces:
  """Verify observation and action spaces match the Hub's interface."""

  def test_observation_space_shape(self):
    """Observation space is Box(4*N + 3)."""
    N = 3
    env = HubTrainingEnv(config=_default_config(num_landlords=N))
    assert env.observation_space.shape == (4 * N + 3,)

  def test_observation_space_bounds(self):
    """Observation space bounded [0, 1]."""
    env = HubTrainingEnv(config=_default_config(num_landlords=3))
    assert np.all(env.observation_space.low == 0.0)
    assert np.all(env.observation_space.high == 1.0)

  def test_action_space_is_multidiscrete(self):
    """Action space is MultiDiscrete([5]*N)."""
    N = 4
    env = HubTrainingEnv(config=_default_config(num_landlords=N))
    assert env.action_space.shape == (N,)
    np.testing.assert_array_equal(env.action_space.nvec, [5] * N)

  def test_different_num_landlords(self):
    """Spaces scale correctly with different landlord counts."""
    for N in [2, 5, 8]:
      env = HubTrainingEnv(config=_default_config(num_landlords=N))
      assert env.observation_space.shape == (4 * N + 3,)
      assert env.action_space.shape == (N,)


# ---------------------------------------------------------------------------
# Test: Reset
# ---------------------------------------------------------------------------

class TestReset:
  """Verify reset returns valid hub observation and info."""

  def test_reset_returns_valid_obs(self):
    """Reset returns observation within bounds."""
    env = HubTrainingEnv(config=_default_config())
    obs, info = env.reset(seed=42)

    assert obs.shape == env.observation_space.shape
    assert np.all(obs >= 0.0)
    assert np.all(obs <= 1.0)

  def test_reset_returns_info_dict(self):
    """Reset returns info dict with hub_reward and compliance_rate."""
    env = HubTrainingEnv(config=_default_config())
    _, info = env.reset(seed=42)

    assert "hub_reward" in info
    assert "compliance_rate" in info

  def test_reset_reproducibility(self):
    """Same seed produces same initial observation."""
    env = HubTrainingEnv(config=_default_config())
    obs1, _ = env.reset(seed=42)
    obs2, _ = env.reset(seed=42)
    np.testing.assert_array_equal(obs1, obs2)


# ---------------------------------------------------------------------------
# Test: Frozen Landlord Policies
# ---------------------------------------------------------------------------

class TestFrozenPolicies:
  """Verify frozen landlord policies are called correctly."""

  def test_callable_policy_is_used(self):
    """Custom callable policy is invoked for each landlord."""
    call_log = []

    def logging_policy(agent_name: str, obs: np.ndarray) -> int:
      call_log.append(agent_name)
      return 2

    N = 3
    env = HubTrainingEnv(
      config=_default_config(num_landlords=N),
      frozen_landlord_policies=logging_policy,
    )
    env.reset(seed=42)

    hub_action = np.array([2, 2, 2], dtype=np.int64)
    env.step(hub_action)

    # Each landlord should have been queried
    assert len(call_log) == N
    assert set(call_log) == {f"landlord_{i}" for i in range(N)}

  def test_none_policy_uses_random(self):
    """None policy defaults to random actions without error."""
    env = HubTrainingEnv(
      config=_default_config(num_landlords=3),
      frozen_landlord_policies=None,
    )
    env.reset(seed=42)

    hub_action = np.array([2, 2, 2], dtype=np.int64)
    obs, reward, terminated, truncated, info = env.step(hub_action)

    # Should complete without error
    assert obs.shape == env.observation_space.shape
    assert isinstance(reward, float)


# ---------------------------------------------------------------------------
# Test: Hub Reward Computation
# ---------------------------------------------------------------------------

class TestHubReward:
  """Verify hub reward matches expected computation."""

  def test_hub_reward_with_full_compliance(self):
    """Hub reward positive when landlords comply with recommendations."""
    N = 3
    env = HubTrainingEnv(
      config=_default_config(num_landlords=N, hub_reward_variant="linear"),
      frozen_landlord_policies=_always_hold_policy,
    )
    env.reset(seed=42)

    # Hub recommends Hold (2) — same as frozen policy
    hub_action = np.array([2, 2, 2], dtype=np.int64)
    _, reward, _, _, info = env.step(hub_action)

    assert reward > 0.0
    assert info["compliance_rate"] == pytest.approx(1.0)

  def test_hub_reward_with_zero_compliance(self):
    """Hub reward is zero when landlords fully defect."""
    N = 3
    env = HubTrainingEnv(
      config=_default_config(num_landlords=N, hub_reward_variant="linear"),
      frozen_landlord_policies=_always_hike_policy,  # Always action 4
    )
    env.reset(seed=42)

    # Hub recommends Panic Cut (0) — opposite of frozen policy
    hub_action = np.array([0, 0, 0], dtype=np.int64)
    _, reward, _, _, info = env.step(hub_action)

    assert reward == pytest.approx(0.0, abs=1e-6)
    assert info["compliance_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Test: Episode Termination
# ---------------------------------------------------------------------------

class TestEpisodeTermination:
  """Verify episode terminates correctly at num_steps."""

  def test_episode_terminates_at_num_steps(self):
    """Episode truncates after config.num_steps months."""
    num_steps = 5
    N = 3
    env = HubTrainingEnv(
      config=_default_config(num_landlords=N, num_steps=num_steps),
      frozen_landlord_policies=_always_hold_policy,
    )
    env.reset(seed=42)

    for step_num in range(num_steps):
      hub_action = np.array([2] * N, dtype=np.int64)
      _, _, terminated, truncated, _ = env.step(hub_action)

      if step_num < num_steps - 1:
        assert not truncated, f"Unexpected truncation at step {step_num}"
      else:
        assert truncated, "Expected truncation at final step"

  def test_full_episode_runs_without_error(self):
    """Can run a complete episode without any errors."""
    num_steps = 10
    N = 3
    env = HubTrainingEnv(
      config=_default_config(num_landlords=N, num_steps=num_steps),
      frozen_landlord_policies=_always_hold_policy,
    )
    env.reset(seed=42)

    total_reward = 0.0
    for _ in range(num_steps):
      hub_action = env.action_space.sample()
      obs, reward, terminated, truncated, info = env.step(hub_action)
      total_reward += reward

      if terminated or truncated:
        break

    # Should have accumulated some reward over 10 steps
    assert total_reward != 0.0
