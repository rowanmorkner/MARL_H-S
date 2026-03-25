"""
Unit tests for the HubSpokeHousingMarketEnv.

Tests cover initialization, observation spaces, hub recommendation injection,
compliance tracking, hub reward computation, and infos dict contents.

Run with: pytest tests/test_hub_spoke_env.py -v
"""

import numpy as np
import pytest

from src.config import SimulationConfig
from src.environment.hub_spoke_env import HubSpokeHousingMarketEnv
from src.environment.housing_env import HousingMarketEnv
from src.agents.base import ACTION_PRICE_MULTIPLIERS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_config(**kw) -> SimulationConfig:
  """Build a SimulationConfig with small defaults for fast tests."""
  defaults = dict(num_tenants=50, num_landlords=3, num_steps=12, seed=42)
  defaults.update(kw)
  return SimulationConfig(**defaults)


def _make_env(hub_policy=None, **config_kw) -> HubSpokeHousingMarketEnv:
  """Convenience helper to build a HubSpokeHousingMarketEnv."""
  config = _default_config(**config_kw)
  return HubSpokeHousingMarketEnv(config=config, hub_policy=hub_policy)


def _deterministic_hub_policy(action: int, num_landlords: int):
  """Returns a hub policy that always recommends the same action for all."""
  def policy(hub_obs: np.ndarray) -> np.ndarray:
    return np.full(num_landlords, action, dtype=np.int64)
  return policy


# ---------------------------------------------------------------------------
# Test: Initialization
# ---------------------------------------------------------------------------

class TestInitialization:
  """Verify the environment initializes with correct agent names and spaces."""

  def test_agent_names(self):
    """Env initializes with correct agent names (landlord_0..N)."""
    env = _make_env(num_landlords=5)
    env.reset(seed=42)
    assert env.agents == [f"landlord_{i}" for i in range(5)]

  def test_possible_agents(self):
    """possible_agents matches expected landlord names."""
    env = _make_env(num_landlords=3)
    assert env.possible_agents == ["landlord_0", "landlord_1", "landlord_2"]

  def test_observation_space_default_info_advantage(self):
    """Default (hub_info_advantage=True): obs is Box(4,)."""
    env = _make_env(num_landlords=3)
    for agent in env.possible_agents:
      space = env.observation_space(agent)
      assert space.shape == (4,)
      assert space.dtype == np.float32

  def test_observation_space_no_info_advantage(self):
    """hub_info_advantage=False: obs is Box(6,)."""
    env = _make_env(num_landlords=3, hub_info_advantage=False)
    for agent in env.possible_agents:
      space = env.observation_space(agent)
      assert space.shape == (6,)

  def test_action_space(self):
    """Action space is Discrete(5) for each landlord."""
    env = _make_env(num_landlords=3)
    for agent in env.possible_agents:
      space = env.action_space(agent)
      assert space.n == 5

  def test_hub_spaces_exposed(self):
    """Hub observation and action spaces are accessible."""
    N = 4
    env = _make_env(num_landlords=N)
    assert env.hub_observation_space.shape == (4 * N + 3,)
    assert env.hub_action_space.shape == (N,)


# ---------------------------------------------------------------------------
# Test: Hub Recommendation Injection
# ---------------------------------------------------------------------------

class TestHubRecommendation:
  """Verify hub recommendations appear correctly in landlord observations."""

  def test_hub_rec_in_last_dim(self):
    """Hub recommendation appears in last obs dim (default: dim 3)."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=4, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    obs, _ = env.reset(seed=42)

    for agent in env.agents:
      # Action 4 → last dim = 4/4 = 1.0
      assert obs[agent][-1] == pytest.approx(1.0, abs=1e-5)

  def test_hub_rec_action0_maps_to_0(self):
    """Hub action 0 (Panic Cut) maps to last obs dim = 0.0."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=0, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    obs, _ = env.reset(seed=42)

    for agent in env.agents:
      assert obs[agent][-1] == pytest.approx(0.0, abs=1e-5)

  def test_hub_rec_action2_maps_to_half(self):
    """Hub action 2 (Hold) maps to last obs dim = 0.5."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=2, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    obs, _ = env.reset(seed=42)

    for agent in env.agents:
      assert obs[agent][-1] == pytest.approx(0.5, abs=1e-5)

  def test_no_hub_policy_defaults_to_half(self):
    """Without hub_policy, last obs dim defaults to 0.5 (Hold)."""
    env = _make_env(hub_policy=None, num_landlords=3)
    obs, _ = env.reset(seed=42)

    for agent in env.agents:
      assert obs[agent][-1] == pytest.approx(0.5, abs=1e-5)

  def test_private_dims_match_base_env(self):
    """First 3 obs dims (private data) match HousingMarketEnv dims 0-2."""
    config = _default_config(num_landlords=3)
    base_env = HousingMarketEnv(config=config)
    hub_env = HubSpokeHousingMarketEnv(config=config, hub_policy=None)

    base_obs, _ = base_env.reset(seed=42)
    hub_obs, _ = hub_env.reset(seed=42)

    for agent in base_env.agents:
      # Private dims: occupancy, rent_norm, expiry_risk
      np.testing.assert_array_almost_equal(
        hub_obs[agent][:3], base_obs[agent][:3], decimal=5,
      )

  def test_no_info_advantage_dims_match_base_env(self):
    """With hub_info_advantage=False, dims 0-4 match HousingMarketEnv."""
    config = _default_config(num_landlords=3, hub_info_advantage=False)
    base_config = _default_config(num_landlords=3)
    base_env = HousingMarketEnv(config=base_config)
    hub_env = HubSpokeHousingMarketEnv(config=config, hub_policy=None)

    base_obs, _ = base_env.reset(seed=42)
    hub_obs, _ = hub_env.reset(seed=42)

    for agent in base_env.agents:
      np.testing.assert_array_almost_equal(
        hub_obs[agent][:5], base_obs[agent], decimal=5,
      )


# ---------------------------------------------------------------------------
# Test: Compliance Tracking
# ---------------------------------------------------------------------------

class TestCompliance:
  """Verify compliance is correctly computed as continuous distance score."""

  def test_full_compliance(self):
    """All landlords comply → all complied scores are 1.0."""
    N = 3
    # Hub recommends action 3 for all
    hub_policy = _deterministic_hub_policy(action=3, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    env.reset(seed=42)

    # All landlords follow the recommendation (action 3)
    actions = {agent: 3 for agent in env.agents}
    _, _, _, _, infos = env.step(actions)

    for agent in env.agents:
      assert infos[agent]["complied"] == pytest.approx(1.0)

  def test_partial_distance(self):
    """Hub=3, landlord=1 → distance=2 → score=0.5."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=3, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    env.reset(seed=42)

    actions = {agent: 1 for agent in env.agents}
    _, _, _, _, infos = env.step(actions)

    for agent in env.agents:
      assert infos[agent]["complied"] == pytest.approx(0.5)

  def test_mixed_compliance(self):
    """Mixed compliance: exact match, partial, and partial."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=2, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    env.reset(seed=42)

    # landlord_0: action=2, distance=0 → 1.0
    # landlord_1: action=4, distance=2 → 0.5
    # landlord_2: action=4, distance=2 → 0.5
    actions = {"landlord_0": 2, "landlord_1": 4, "landlord_2": 4}
    _, _, _, _, infos = env.step(actions)

    assert infos["landlord_0"]["complied"] == pytest.approx(1.0)
    assert infos["landlord_1"]["complied"] == pytest.approx(0.5)
    assert infos["landlord_2"]["complied"] == pytest.approx(0.5)

  def test_compliance_gradient_scores(self):
    """Sweep all 25 action pairs and verify compliance formula."""
    N = 1
    for hub_action in range(5):
      hub_policy = _deterministic_hub_policy(action=hub_action, num_landlords=N)
      env = _make_env(hub_policy=hub_policy, num_landlords=N)
      env.reset(seed=42)

      for ll_action in range(5):
        env.reset(seed=42)
        actions = {"landlord_0": ll_action}
        _, _, _, _, infos = env.step(actions)
        expected = max(0.0, 1.0 - abs(ll_action - hub_action) / 4.0)
        assert infos["landlord_0"]["complied"] == pytest.approx(expected), (
          f"hub={hub_action}, ll={ll_action}: expected {expected}"
        )


# ---------------------------------------------------------------------------
# Test: Hub Reward
# ---------------------------------------------------------------------------

class TestHubReward:
  """Verify hub reward computation under different compliance scenarios."""

  def test_hub_reward_zero_when_max_distance(self):
    """Hub reward is zero when all landlords are at max distance (linear variant)."""
    N = 3
    # Hub recommends action 0, landlords do action 4 (distance=4 → score=0.0)
    hub_policy = _deterministic_hub_policy(action=0, num_landlords=N)
    config = _default_config(num_landlords=N, hub_reward_variant="linear")
    env = HubSpokeHousingMarketEnv(config=config, hub_policy=hub_policy)
    env.reset(seed=42)

    actions = {agent: 4 for agent in env.agents}
    env.step(actions)

    # Distance=4 → compliance=0.0 → hub reward should be 0
    assert env._last_hub_reward == pytest.approx(0.0, abs=1e-6)

  def test_hub_reward_positive_when_all_comply(self):
    """Hub reward equals sum of profits when all comply (linear variant)."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=2, num_landlords=N)
    config = _default_config(num_landlords=N, hub_reward_variant="linear")
    env = HubSpokeHousingMarketEnv(config=config, hub_policy=hub_policy)
    env.reset(seed=42)

    # All comply with Hold recommendation
    actions = {agent: 2 for agent in env.agents}
    _, rewards, _, _, _ = env.step(actions)

    # Hub reward = sum of profits (all comply) / reward_norm
    expected_hub_reward = sum(rewards.values())
    assert env._last_hub_reward == pytest.approx(expected_hub_reward, abs=1e-4)

  def test_hub_reward_partial_compliance(self):
    """Hub reward reflects compliance-weighted landlord profits."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=2, num_landlords=N)
    config = _default_config(num_landlords=N, hub_reward_variant="linear")
    env = HubSpokeHousingMarketEnv(config=config, hub_policy=hub_policy)
    env.reset(seed=42)

    # landlord_0: action=2, distance=0 → score=1.0
    # landlord_1: action=4, distance=2 → score=0.5
    # landlord_2: action=0, distance=2 → score=0.5
    actions = {"landlord_0": 2, "landlord_1": 4, "landlord_2": 0}
    _, rewards, _, _, _ = env.step(actions)

    # All landlords have non-zero compliance weight, so hub reward
    # should be positive but less than full sum of rewards
    assert env._last_hub_reward > 0.0
    assert env._last_hub_reward < sum(rewards.values())


# ---------------------------------------------------------------------------
# Test: Infos Dict
# ---------------------------------------------------------------------------

class TestInfosDict:
  """Verify infos dict contains required hub-specific fields."""

  def test_infos_contain_hub_recommendation(self):
    """Infos dict contains hub_recommendation for each landlord."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=3, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    env.reset(seed=42)

    actions = {agent: 2 for agent in env.agents}
    _, _, _, _, infos = env.step(actions)

    for agent in env.agents:
      assert "hub_recommendation" in infos[agent]
      # After step, hub generates new recommendations; check they're valid ints
      assert isinstance(infos[agent]["hub_recommendation"], int)
      assert 0 <= infos[agent]["hub_recommendation"] <= 4

  def test_infos_contain_complied(self):
    """Infos dict contains complied flag for each landlord."""
    env = _make_env(num_landlords=3)
    env.reset(seed=42)

    actions = {agent: 2 for agent in env.agents}
    _, _, _, _, infos = env.step(actions)

    for agent in env.agents:
      assert "complied" in infos[agent]
      assert isinstance(infos[agent]["complied"], float)
      assert 0.0 <= infos[agent]["complied"] <= 1.0

  def test_infos_contain_recommended_price(self):
    """Infos dict contains recommended_price for each landlord."""
    N = 3
    hub_policy = _deterministic_hub_policy(action=4, num_landlords=N)
    env = _make_env(hub_policy=hub_policy, num_landlords=N)
    env.reset(seed=42)

    actions = {agent: 2 for agent in env.agents}
    _, _, _, _, infos = env.step(actions)

    for agent in env.agents:
      assert "recommended_price" in infos[agent]
      assert isinstance(infos[agent]["recommended_price"], float)
      assert infos[agent]["recommended_price"] > 0.0


# ---------------------------------------------------------------------------
# Test: Episode Lifecycle
# ---------------------------------------------------------------------------

class TestEpisodeLifecycle:
  """Verify episode length, truncation, and reset behavior."""

  def test_episode_truncates_at_num_steps(self):
    """Episode truncates after config.num_steps months."""
    env = _make_env(num_steps=5, num_landlords=2)
    env.reset(seed=42)

    for step_num in range(5):
      actions = {agent: 2 for agent in env.agents}
      _, _, _, truncated, _ = env.step(actions)

      if step_num < 4:
        assert not any(truncated.values()), f"Unexpected truncation at step {step_num}"
      else:
        assert all(truncated.values()), "Expected truncation at final step"

  def test_agents_cleared_after_truncation(self):
    """Agent list is cleared after episode truncation."""
    env = _make_env(num_steps=3, num_landlords=2)
    env.reset(seed=42)

    for _ in range(3):
      actions = {agent: 2 for agent in env.agents}
      env.step(actions)

    assert env.agents == []

  def test_reset_restores_agents(self):
    """Reset restores agents after a completed episode."""
    env = _make_env(num_steps=2, num_landlords=2)
    env.reset(seed=42)

    # Complete an episode
    for _ in range(2):
      actions = {agent: 2 for agent in env.agents}
      env.step(actions)

    assert env.agents == []

    # Reset should restore agents
    env.reset(seed=43)
    assert len(env.agents) == 2


# ---------------------------------------------------------------------------
# Test: Physics Engine Equivalence
# ---------------------------------------------------------------------------

class TestPhysicsEquivalence:
  """Verify that PhysicsEngine state matches HousingMarketEnv given same actions."""

  def test_same_actions_same_rewards(self):
    """Given identical actions and seeds, hub env produces same rewards as base env."""
    config = _default_config(num_landlords=3)

    base_env = HousingMarketEnv(config=config)
    hub_env = HubSpokeHousingMarketEnv(config=config, hub_policy=None)

    base_env.reset(seed=42)
    hub_env.reset(seed=42)

    # Same actions for both
    actions = {agent: 2 for agent in base_env.agents}

    base_obs, base_rw, _, _, _ = base_env.step(actions)
    hub_obs, hub_rw, _, _, _ = hub_env.step(actions)

    # Rewards should be identical (same physics, same actions)
    for agent in base_env.agents:
      assert base_rw[agent] == pytest.approx(hub_rw[agent], abs=1e-5)

    # Private obs dims (0-2) should match
    for agent in base_env.agents:
      np.testing.assert_array_almost_equal(
        hub_obs[agent][:3], base_obs[agent][:3], decimal=5,
      )
