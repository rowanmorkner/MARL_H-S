"""
Unit tests for Phase 2 two-level training utilities.

Tests cover:
- freeze/thaw policy utilities (freeze_policy, create_frozen_hub_policy,
  create_frozen_landlord_policies)
- Parameterized make_env() and train_ippo() for hub env (env_class, env_kwargs)
- train_hub() function
- End-to-end two-level training loop (1 outer epoch)
- ConvergenceChecker criteria
- Integration with HubTrainingEnv and HubSpokeHousingMarketEnv

Run with: pytest tests/test_two_level_training.py -v
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from gymnasium import Env
from gymnasium.spaces import Box, Discrete, MultiDiscrete
from stable_baselines3 import PPO

from src.config import SimulationConfig
from src.training import (
    freeze_policy,
    thaw_policy,
    create_frozen_hub_policy,
    create_frozen_landlord_policies,
    make_env,
    train_ippo,
    train_hub,
    TrainingConfig,
)
from src.environment.hub_training_env import HubTrainingEnv
from src.environment.hub_spoke_env import HubSpokeHousingMarketEnv
from src.environment.housing_env import HousingMarketEnv

# Import ConvergenceChecker from src and _evaluate_epoch from the training script
from src.convergence import ConvergenceChecker
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "scripts"))
from train_two_level import _evaluate_epoch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_config(**kw) -> SimulationConfig:
    """Build a SimulationConfig with small defaults for fast tests."""
    defaults = dict(num_tenants=50, num_landlords=3, num_steps=5, seed=42)
    defaults.update(kw)
    return SimulationConfig(**defaults)


class _DummyHubEnv(Env):
    """Minimal Gymnasium env matching Hub's obs/action spaces for training fixtures."""

    def __init__(self, n: int):
        super().__init__()
        self.observation_space = Box(low=0.0, high=1.0, shape=(4 * n + 3,), dtype=np.float32)
        self.action_space = MultiDiscrete([5] * n)
        self._n = n

    def reset(self, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}


class _DummyLandlordEnv(Env):
    """Minimal Gymnasium env matching landlord's 4-dim obs / Discrete(5) action.

    Default hub_info_advantage=True gives 4-dim obs:
    [occupancy, rent_norm, expiry_risk, hub_rec_norm]
    """

    def __init__(self):
        super().__init__()
        self.observation_space = Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = Discrete(5)

    def reset(self, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}


def _train_dummy_hub_model(num_landlords: int) -> PPO:
    """Train a minimal hub PPO model for testing (not saved to disk)."""
    env = _DummyHubEnv(num_landlords)
    model = PPO("MlpPolicy", env, n_steps=32, batch_size=16, n_epochs=1, verbose=0, device="cpu")
    model.learn(total_timesteps=64)
    return model


def _train_dummy_landlord_model() -> PPO:
    """Train a minimal landlord PPO model for testing (not saved to disk)."""
    env = _DummyLandlordEnv()
    model = PPO("MlpPolicy", env, n_steps=32, batch_size=16, n_epochs=1, verbose=0, device="cpu")
    model.learn(total_timesteps=64)
    return model


# ---------------------------------------------------------------------------
# Test: freeze_policy()
# ---------------------------------------------------------------------------

class TestFreezePolicy:
    """Verify freeze_policy() disables training mode and gradients."""

    def test_returns_same_model(self):
        """freeze_policy() returns the same model instance for chaining."""
        model = _train_dummy_hub_model(num_landlords=3)
        result = freeze_policy(model)
        assert result is model

    def test_eval_mode_set(self):
        """After freezing, policy is in eval mode (not training)."""
        model = _train_dummy_hub_model(num_landlords=3)
        freeze_policy(model)
        assert not model.policy.training

    def test_all_params_no_grad(self):
        """After freezing, all policy parameters have requires_grad=False."""
        model = _train_dummy_hub_model(num_landlords=3)
        freeze_policy(model)
        for name, param in model.policy.named_parameters():
            assert not param.requires_grad, f"Parameter {name} still requires grad"

    def test_frozen_model_still_predicts(self):
        """Frozen model can still run inference via predict()."""
        model = _train_dummy_hub_model(num_landlords=3)
        freeze_policy(model)
        obs = np.random.rand(4 * 3 + 3).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        # Should return valid MultiDiscrete actions
        assert action.shape == (3,)
        assert np.all(action >= 0)
        assert np.all(action <= 4)

    def test_frozen_predict_is_deterministic(self):
        """Frozen model produces identical outputs for same input."""
        model = _train_dummy_hub_model(num_landlords=3)
        freeze_policy(model)
        obs = np.random.rand(4 * 3 + 3).astype(np.float32)
        action1, _ = model.predict(obs, deterministic=True)
        action2, _ = model.predict(obs, deterministic=True)
        np.testing.assert_array_equal(action1, action2)

    def test_param_count_unchanged(self):
        """Freezing doesn't remove or add any parameters."""
        model = _train_dummy_hub_model(num_landlords=3)
        param_count_before = sum(1 for _ in model.policy.parameters())
        freeze_policy(model)
        param_count_after = sum(1 for _ in model.policy.parameters())
        assert param_count_before == param_count_after


# ---------------------------------------------------------------------------
# Test: create_frozen_hub_policy()
# ---------------------------------------------------------------------------

class TestCreateFrozenHubPolicy:
    """Verify create_frozen_hub_policy() returns a correct callable."""

    def test_returns_callable(self):
        """create_frozen_hub_policy() returns a callable."""
        model = _train_dummy_hub_model(num_landlords=3)
        policy_fn = create_frozen_hub_policy(model, num_landlords=3)
        assert callable(policy_fn)

    def test_output_shape(self):
        """Frozen hub policy returns array of shape (N,)."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(model, num_landlords=N)
        obs = np.random.rand(4 * N + 3).astype(np.float32)
        recs = policy_fn(obs)
        assert recs.shape == (N,)

    def test_output_dtype_int64(self):
        """Frozen hub policy returns int64 actions."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(model, num_landlords=N)
        obs = np.random.rand(4 * N + 3).astype(np.float32)
        recs = policy_fn(obs)
        assert recs.dtype == np.int64

    def test_output_range(self):
        """All recommended actions are in [0, 4]."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(model, num_landlords=N)

        for _ in range(20):
            obs = np.random.rand(4 * N + 3).astype(np.float32)
            recs = policy_fn(obs)
            assert np.all(recs >= 0)
            assert np.all(recs <= 4)

    def test_deterministic_output(self):
        """Same obs produces same recommendations (frozen = deterministic)."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(model, num_landlords=N)
        obs = np.random.rand(4 * N + 3).astype(np.float32)

        recs1 = policy_fn(obs)
        recs2 = policy_fn(obs)
        np.testing.assert_array_equal(recs1, recs2)

    def test_model_is_frozen_after_creation(self):
        """The underlying model has requires_grad=False after wrapping."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        create_frozen_hub_policy(model, num_landlords=N)

        for name, param in model.policy.named_parameters():
            assert not param.requires_grad, f"Parameter {name} still requires grad"

    def test_works_with_hub_spoke_env(self):
        """Frozen hub policy integrates correctly with HubSpokeHousingMarketEnv."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(model, num_landlords=N)

        config = _default_config(num_landlords=N)
        env = HubSpokeHousingMarketEnv(config=config, hub_policy=policy_fn)
        obs, _ = env.reset(seed=42)

        # Hub recommendation should appear in last dim of each landlord's obs
        for agent in env.agents:
            assert obs[agent].shape == (4,)
            # Last dim should be a valid normalized value [0, 1]
            assert 0.0 <= obs[agent][-1] <= 1.0

        # Should be able to step without error
        actions = {agent: 2 for agent in env.agents}
        obs2, rewards, terminated, truncated, infos = env.step(actions)
        for agent in env.agents:
            assert "hub_recommendation" in infos[agent]


# ---------------------------------------------------------------------------
# Test: create_frozen_landlord_policies()
# ---------------------------------------------------------------------------

class TestCreateFrozenLandlordPolicies:
    """Verify create_frozen_landlord_policies() returns a frozen PPO model."""

    def test_returns_ppo_model(self):
        """create_frozen_landlord_policies() returns a PPO model."""
        model = _train_dummy_landlord_model()
        result = create_frozen_landlord_policies(model)
        assert isinstance(result, PPO)

    def test_returns_same_model(self):
        """Returns the same model instance (frozen in-place)."""
        model = _train_dummy_landlord_model()
        result = create_frozen_landlord_policies(model)
        assert result is model

    def test_model_is_frozen(self):
        """All parameters have requires_grad=False after freezing."""
        model = _train_dummy_landlord_model()
        create_frozen_landlord_policies(model)
        for name, param in model.policy.named_parameters():
            assert not param.requires_grad, f"Parameter {name} still requires grad"

    def test_frozen_model_predicts_landlord_obs(self):
        """Frozen landlord model can predict from 4-dim observations."""
        model = _train_dummy_landlord_model()
        frozen = create_frozen_landlord_policies(model)
        obs = np.random.rand(4).astype(np.float32)
        action, _ = frozen.predict(obs, deterministic=True)
        assert 0 <= int(action) <= 4

    def test_works_with_hub_training_env(self):
        """Frozen landlord model integrates correctly with HubTrainingEnv."""
        N = 3
        landlord_model = _train_dummy_landlord_model()
        frozen = create_frozen_landlord_policies(landlord_model)

        config = _default_config(num_landlords=N, num_steps=3)
        env = HubTrainingEnv(config=config, frozen_landlord_policies=frozen)
        obs, info = env.reset(seed=42)

        # Hub obs should be correct shape
        assert obs.shape == (4 * N + 3,)

        # Should be able to step through a full episode
        for _ in range(3):
            hub_action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(hub_action)
            assert isinstance(reward, float)
            if terminated or truncated:
                break


# ---------------------------------------------------------------------------
# Test: Frozen policies don't update weights
# ---------------------------------------------------------------------------

class TestFrozenWeightsImmutable:
    """Verify that frozen policies maintain identical weights across inference."""

    def test_hub_weights_unchanged_after_many_predictions(self):
        """Hub model weights don't change across many predict() calls."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        freeze_policy(model)

        # Capture initial weights
        initial_weights = {
            name: param.data.clone()
            for name, param in model.policy.named_parameters()
        }

        # Run many predictions
        for _ in range(50):
            obs = np.random.rand(4 * N + 3).astype(np.float32)
            model.predict(obs, deterministic=True)

        # All weights should be exactly identical
        for name, param in model.policy.named_parameters():
            torch.testing.assert_close(
                param.data, initial_weights[name],
                msg=f"Weight {name} changed after frozen inference",
            )

    def test_landlord_weights_unchanged_after_many_predictions(self):
        """Landlord model weights don't change across many predict() calls."""
        model = _train_dummy_landlord_model()
        create_frozen_landlord_policies(model)

        # Capture initial weights
        initial_weights = {
            name: param.data.clone()
            for name, param in model.policy.named_parameters()
        }

        # Run many predictions
        for _ in range(50):
            obs = np.random.rand(4).astype(np.float32)
            model.predict(obs, deterministic=True)

        # All weights should be exactly identical
        for name, param in model.policy.named_parameters():
            torch.testing.assert_close(
                param.data, initial_weights[name],
                msg=f"Weight {name} changed after frozen inference",
            )

    def test_hub_weights_unchanged_through_env_episode(self):
        """Hub policy weights don't change when used inside HubSpokeHousingMarketEnv."""
        N = 3
        model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(model, num_landlords=N)

        # Capture initial weights
        initial_weights = {
            name: param.data.clone()
            for name, param in model.policy.named_parameters()
        }

        # Run a full episode
        config = _default_config(num_landlords=N, num_steps=5)
        env = HubSpokeHousingMarketEnv(config=config, hub_policy=policy_fn)
        env.reset(seed=42)

        for _ in range(5):
            actions = {agent: 2 for agent in env.agents}
            env.step(actions)
            if not env.agents:
                break

        # Weights should be identical
        for name, param in model.policy.named_parameters():
            torch.testing.assert_close(
                param.data, initial_weights[name],
                msg=f"Hub weight {name} changed during env episode",
            )

    def test_landlord_weights_unchanged_through_hub_env_episode(self):
        """Landlord policy weights don't change inside HubTrainingEnv."""
        N = 3
        landlord_model = _train_dummy_landlord_model()
        frozen = create_frozen_landlord_policies(landlord_model)

        # Capture initial weights
        initial_weights = {
            name: param.data.clone()
            for name, param in landlord_model.policy.named_parameters()
        }

        # Run a full episode
        config = _default_config(num_landlords=N, num_steps=5)
        env = HubTrainingEnv(config=config, frozen_landlord_policies=frozen)
        env.reset(seed=42)

        for _ in range(5):
            hub_action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(hub_action)
            if terminated or truncated:
                break

        # Weights should be identical
        for name, param in landlord_model.policy.named_parameters():
            torch.testing.assert_close(
                param.data, initial_weights[name],
                msg=f"Landlord weight {name} changed during hub env episode",
            )


# ---------------------------------------------------------------------------
# Test: make_env() parameterization (env_class, env_kwargs)
# ---------------------------------------------------------------------------

class TestMakeEnvParameterization:
    """Verify make_env() works with both default and hub-spoke env classes."""

    def test_default_env_class_is_housing_market(self):
        """make_env() with no env_class uses HousingMarketEnv (5-dim obs)."""
        config = _default_config()
        vec_env = make_env(config)
        obs = vec_env.reset()
        # HousingMarketEnv has 5-dim obs per landlord
        assert vec_env.observation_space.shape == (5,)
        vec_env.close()

    def test_hub_spoke_env_class_produces_6dim_obs(self):
        """make_env() with HubSpokeHousingMarketEnv produces 6-dim obs."""
        config = _default_config()
        vec_env = make_env(
            config,
            env_class=HubSpokeHousingMarketEnv,
            env_kwargs={"hub_policy": None},
        )
        # HubSpokeHousingMarketEnv has 4-dim obs (3 private + hub rec)
        assert vec_env.observation_space.shape == (4,)
        obs = vec_env.reset()
        assert obs.shape[1] == 4  # (num_envs, 4)
        vec_env.close()

    def test_hub_spoke_with_frozen_hub_policy(self):
        """make_env() with frozen hub policy produces valid observations."""
        N = 3
        hub_model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(hub_model, num_landlords=N)

        config = _default_config(num_landlords=N)
        vec_env = make_env(
            config,
            env_class=HubSpokeHousingMarketEnv,
            env_kwargs={"hub_policy": policy_fn},
        )
        obs = vec_env.reset()
        assert obs.shape == (N, 4)
        vec_env.close()

    def test_action_space_unchanged(self):
        """Action space is Discrete(5) regardless of env_class."""
        config = _default_config()

        # Control env
        vec_control = make_env(config)
        assert vec_control.action_space.n == 5
        vec_control.close()

        # Treatment env
        vec_treatment = make_env(
            config,
            env_class=HubSpokeHousingMarketEnv,
            env_kwargs={"hub_policy": None},
        )
        assert vec_treatment.action_space.n == 5
        vec_treatment.close()


# ---------------------------------------------------------------------------
# Test: train_ippo() with default args (backward compatibility)
# ---------------------------------------------------------------------------

class TestTrainIppoBackwardCompat:
    """Verify train_ippo() still works with default args (no env_class)."""

    def test_default_train_ippo_completes(self):
        """train_ippo() with minimal config completes and returns expected keys."""
        config = _default_config(num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
            )

        # Verify expected return keys
        assert "model_path" in result
        assert "total_timesteps" in result
        assert "training_time_s" in result
        assert "mean_reward_per_step" in result
        assert "total_eval_reward" in result
        assert "landlord_model" in result

    def test_default_train_saves_model(self):
        """train_ippo() saves model to disk."""
        config = _default_config(num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
            )
            # Model file should exist
            assert Path(result["model_path"]).exists()

    def test_returns_landlord_model(self):
        """train_ippo() returns the trained PPO model in results."""
        config = _default_config(num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
            )
            assert isinstance(result["landlord_model"], PPO)


# ---------------------------------------------------------------------------
# Test: train_ippo() with HubSpokeHousingMarketEnv
# ---------------------------------------------------------------------------

class TestTrainIppoWithHubEnv:
    """Verify train_ippo() works with env_class=HubSpokeHousingMarketEnv."""

    def test_train_with_hub_env_completes(self):
        """train_ippo() with hub spoke env completes without error."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            assert result["total_timesteps"] > 0
            assert isinstance(result["landlord_model"], PPO)

    def test_hub_env_model_has_6dim_obs(self):
        """Model trained on hub env has 6-dim observation space."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            model = result["landlord_model"]
            # The model's observation space should be Box(4,)
            assert model.observation_space.shape == (4,)

    def test_hub_env_with_frozen_hub_policy(self):
        """train_ippo() works with a frozen hub policy in env_kwargs."""
        N = 3
        hub_model = _train_dummy_hub_model(num_landlords=N)
        policy_fn = create_frozen_hub_policy(hub_model, num_landlords=N)

        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": policy_fn},
            )
            assert result["total_timesteps"] > 0

    def test_model_save_load_roundtrip(self):
        """Model trained on hub env can be saved and loaded."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            # Load the saved model
            loaded_model = PPO.load(result["model_path"])
            assert loaded_model.observation_space.shape == (4,)

            # Verify it can predict
            obs = np.random.rand(4).astype(np.float32)
            action, _ = loaded_model.predict(obs, deterministic=True)
            assert 0 <= int(action) <= 4

    def test_resume_training_with_landlord_model(self):
        """train_ippo() can resume training with an existing landlord_model."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            # First round of training
            result1 = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir) / "round1",
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            model = result1["landlord_model"]

            # Second round of training, resuming from existing model
            result2 = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir) / "round2",
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
                landlord_model=model,
            )
            # Should complete and return a model
            assert isinstance(result2["landlord_model"], PPO)
            assert Path(result2["model_path"]).exists()


# ---------------------------------------------------------------------------
# Test: train_hub() function
# ---------------------------------------------------------------------------

class TestTrainHub:
    """Verify train_hub() trains a hub model against frozen landlords."""

    def test_train_hub_completes(self):
        """train_hub() completes without error and returns expected keys."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        # Use a callable policy for frozen landlords (simpler for test)
        def _always_hold(agent_name: str, obs: np.ndarray) -> int:
            return 2

        result = train_hub(
            sim_config=config,
            frozen_landlord_policies=_always_hold,
            total_timesteps=10,
            verbose=0,
        )

        assert "hub_model" in result
        assert "total_timesteps" in result
        assert "training_time_s" in result
        assert "mean_eval_reward" in result
        assert isinstance(result["hub_model"], PPO)

    def test_train_hub_saves_model(self):
        """train_hub() saves model when save_dir is provided."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        def _always_hold(agent_name: str, obs: np.ndarray) -> int:
            return 2

        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_hub(
                sim_config=config,
                frozen_landlord_policies=_always_hold,
                total_timesteps=10,
                save_dir=Path(tmpdir),
                verbose=0,
            )
            assert result["model_path"] is not None
            assert Path(result["model_path"]).exists()

    def test_train_hub_no_save(self):
        """train_hub() returns None model_path when save_dir is None."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        def _always_hold(agent_name: str, obs: np.ndarray) -> int:
            return 2

        result = train_hub(
            sim_config=config,
            frozen_landlord_policies=_always_hold,
            total_timesteps=10,
            verbose=0,
        )
        assert result["model_path"] is None

    def test_train_hub_with_frozen_ppo_model(self):
        """train_hub() works with a frozen PPO model as landlord policies."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        landlord_model = _train_dummy_landlord_model()
        frozen = create_frozen_landlord_policies(landlord_model)

        result = train_hub(
            sim_config=config,
            frozen_landlord_policies=frozen,
            total_timesteps=10,
            verbose=0,
        )
        assert isinstance(result["hub_model"], PPO)

    def test_train_hub_obs_action_spaces(self):
        """Hub model has correct obs space Box(4*N+3) and MultiDiscrete action."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        def _always_hold(agent_name: str, obs: np.ndarray) -> int:
            return 2

        result = train_hub(
            sim_config=config,
            frozen_landlord_policies=_always_hold,
            total_timesteps=10,
            verbose=0,
        )
        hub_model = result["hub_model"]
        assert hub_model.observation_space.shape == (4 * N + 3,)
        assert hub_model.action_space.shape == (N,)

    def test_train_hub_resume_training(self):
        """train_hub() can resume training with an existing hub_model."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        def _always_hold(agent_name: str, obs: np.ndarray) -> int:
            return 2

        # First round
        result1 = train_hub(
            sim_config=config,
            frozen_landlord_policies=_always_hold,
            total_timesteps=10,
            verbose=0,
        )
        hub_model = result1["hub_model"]

        # Second round, resuming from existing model
        result2 = train_hub(
            sim_config=config,
            frozen_landlord_policies=_always_hold,
            total_timesteps=10,
            hub_model=hub_model,
            verbose=0,
        )
        assert isinstance(result2["hub_model"], PPO)


# ---------------------------------------------------------------------------
# Test: ConvergenceChecker
# ---------------------------------------------------------------------------

class TestConvergenceChecker:
    """Verify convergence detection under various conditions."""

    def test_no_convergence_before_window(self):
        """Not enough data to converge until window_size epochs recorded."""
        checker = ConvergenceChecker(window_size=5)
        for _ in range(4):
            checker.update(landlord_reward=1.0, compliance_rate=0.5, price_cv=0.5)
        converged, reason = checker.is_converged()
        assert not converged
        assert reason == ""

    def test_reward_variance_convergence(self):
        """Converges when landlord reward variance is below threshold."""
        checker = ConvergenceChecker(
            reward_var_threshold=0.01,
            compliance_slope_threshold=1e-10,  # Disable slope check
            price_cv_threshold=1e-10,          # Disable price CV check
            window_size=3,
        )
        # Feed constant reward values -> variance = 0
        for _ in range(3):
            checker.update(landlord_reward=0.5, compliance_rate=0.5, price_cv=0.5)

        converged, reason = checker.is_converged()
        assert converged
        assert "landlord reward variance" in reason

    def test_compliance_slope_convergence(self):
        """Converges when compliance rate slope is flat."""
        checker = ConvergenceChecker(
            reward_var_threshold=1e-10,         # Disable reward check
            compliance_slope_threshold=0.01,
            price_cv_threshold=1e-10,           # Disable price CV check
            window_size=5,
        )
        # Feed increasing rewards (high variance) but flat compliance
        for i in range(5):
            checker.update(
                landlord_reward=float(i),       # High variance -> no reward convergence
                compliance_rate=0.5,            # Flat -> slope = 0
                price_cv=0.5,
            )

        converged, reason = checker.is_converged()
        assert converged
        assert "compliance slope" in reason

    def test_price_cv_convergence(self):
        """Converges when price CV drops below threshold."""
        checker = ConvergenceChecker(
            reward_var_threshold=1e-10,          # Disable reward check
            compliance_slope_threshold=1e-10,    # Disable slope check
            price_cv_threshold=0.05,
            window_size=3,
        )
        # Feed high reward variance, trending compliance, but low price_cv
        for i in range(3):
            checker.update(
                landlord_reward=float(i * 10),    # High variance
                compliance_rate=0.1 * (i + 1),    # Trending up
                price_cv=0.01,                     # Low CV
            )

        converged, reason = checker.is_converged()
        assert converged
        assert "price CV" in reason

    def test_no_false_convergence_with_noisy_data(self):
        """High variance data should not trigger convergence."""
        checker = ConvergenceChecker(
            reward_var_threshold=0.001,
            compliance_slope_threshold=0.001,
            price_cv_threshold=0.001,
            window_size=5,
        )
        # Feed very noisy data
        rng = np.random.RandomState(42)
        for _ in range(10):
            checker.update(
                landlord_reward=rng.uniform(-10, 10),
                compliance_rate=rng.uniform(0, 1),
                price_cv=rng.uniform(0.1, 1.0),
            )

        converged, _ = checker.is_converged()
        assert not converged

    def test_max_epochs_always_terminates(self):
        """Convergence check can return False indefinitely; max epochs is external."""
        # ConvergenceChecker doesn't enforce max epochs itself.
        # This test verifies the loop can run past window_size without
        # false convergence when thresholds are very tight.
        checker = ConvergenceChecker(
            reward_var_threshold=1e-15,       # Almost impossible to trigger
            compliance_slope_threshold=1e-15,
            price_cv_threshold=1e-15,
            window_size=3,
        )
        for i in range(20):
            checker.update(
                landlord_reward=float(i),
                compliance_rate=0.5 + 0.02 * i,
                price_cv=0.1 + 0.01 * i,
            )
            converged, _ = checker.is_converged()
            # With tight thresholds and trending data, should never converge
            assert not converged, f"False convergence at iteration {i}"

    def test_update_accumulates_history(self):
        """Each update() call adds to internal history buffers."""
        checker = ConvergenceChecker(window_size=3)
        assert len(checker._landlord_rewards) == 0

        checker.update(landlord_reward=1.0, compliance_rate=0.5, price_cv=0.1)
        assert len(checker._landlord_rewards) == 1
        assert len(checker._compliance_rates) == 1
        assert len(checker._price_cvs) == 1

        checker.update(landlord_reward=2.0, compliance_rate=0.6, price_cv=0.2)
        assert len(checker._landlord_rewards) == 2


# ---------------------------------------------------------------------------
# Test: End-to-end two-level training (1 outer epoch)
# ---------------------------------------------------------------------------

class TestEndToEndTwoLevelTraining:
    """Integration tests for one full outer epoch of two-level training."""

    def test_one_outer_epoch_completes(self):
        """One outer epoch (landlord train + hub train) completes without error."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Phase A: Train landlords (no hub yet)
            landlord_results = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=save_dir,
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            landlord_model = landlord_results["landlord_model"]
            assert isinstance(landlord_model, PPO)

            # Phase B: Train hub against frozen landlords
            frozen_landlord = create_frozen_landlord_policies(landlord_model)
            hub_results = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord,
                total_timesteps=10,
                save_dir=save_dir,
                verbose=0,
            )
            hub_model = hub_results["hub_model"]
            assert isinstance(hub_model, PPO)

    def test_checkpoints_saved_to_expected_paths(self):
        """Both hub and landlord checkpoints are saved to disk."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Train landlords
            landlord_results = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=save_dir,
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            landlord_model = landlord_results["landlord_model"]

            # Save landlord checkpoint (as the real script does)
            landlord_model.save(str(save_dir / "landlord_epoch_0"))
            assert (save_dir / "landlord_epoch_0.zip").exists()

            # Train hub
            frozen_landlord = create_frozen_landlord_policies(landlord_model)
            hub_results = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord,
                total_timesteps=10,
                save_dir=save_dir,
                verbose=0,
            )
            hub_model = hub_results["hub_model"]

            # Save hub checkpoint
            hub_model.save(str(save_dir / "hub_epoch_0"))
            assert (save_dir / "hub_epoch_0.zip").exists()

            # Final models
            landlord_model.save(str(save_dir / "landlord_model"))
            hub_model.save(str(save_dir / "hub_model"))
            assert (save_dir / "landlord_model.zip").exists()
            assert (save_dir / "hub_model.zip").exists()

    def test_training_log_schema(self):
        """Training log JSON has expected schema after one epoch."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Train landlords
            landlord_results = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=save_dir,
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            landlord_model = landlord_results["landlord_model"]

            # Train hub
            frozen_landlord = create_frozen_landlord_policies(landlord_model)
            hub_results = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord,
                total_timesteps=10,
                verbose=0,
            )
            hub_model = hub_results["hub_model"]

            # Evaluate epoch metrics
            epoch_metrics = _evaluate_epoch(config, hub_model, landlord_model)

            # Build training log record (same schema as train_two_level.py)
            epoch_record = {
                "outer_epoch": 0,
                "landlord_mean_reward": landlord_results["total_eval_reward"],
                "landlord_training_time_s": landlord_results["training_time_s"],
                "hub_mean_reward": hub_results["mean_eval_reward"],
                "hub_training_time_s": hub_results["training_time_s"],
                "compliance_rate": epoch_metrics["compliance_rate"],
                "mean_price": epoch_metrics["mean_price"],
                "price_cv": epoch_metrics["price_cv"],
                "vacancy_rate": epoch_metrics["vacancy_rate"],
                "epoch_time_s": 0.0,
            }

            # Write and verify JSON
            log_path = save_dir / "training_log.json"
            with open(log_path, "w") as f:
                json.dump([epoch_record], f, indent=2)

            # Re-read and verify schema
            with open(log_path) as f:
                loaded = json.load(f)

            assert len(loaded) == 1
            record = loaded[0]
            assert record["outer_epoch"] == 0
            assert isinstance(record["landlord_mean_reward"], float)
            assert isinstance(record["hub_mean_reward"], float)
            assert isinstance(record["compliance_rate"], float)
            assert isinstance(record["mean_price"], float)
            assert isinstance(record["price_cv"], float)
            assert isinstance(record["vacancy_rate"], float)

    def test_compliance_rate_is_valid_float(self):
        """Compliance rate from _evaluate_epoch is a float in [0, 1]."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        hub_model = _train_dummy_hub_model(num_landlords=N)
        landlord_model = _train_dummy_landlord_model()

        epoch_metrics = _evaluate_epoch(config, hub_model, landlord_model)
        assert isinstance(epoch_metrics["compliance_rate"], float)
        assert 0.0 <= epoch_metrics["compliance_rate"] <= 1.0

    def test_hub_obs_and_landlord_obs_shapes(self):
        """Hub obs is Box(4*N+3) and landlord obs is Box(6,) during training."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Train landlords on hub spoke env
            result = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=Path(tmpdir),
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            # Landlord model has 4-dim obs
            assert result["landlord_model"].observation_space.shape == (4,)

            # Train hub
            frozen_landlord = create_frozen_landlord_policies(result["landlord_model"])
            hub_result = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord,
                total_timesteps=10,
                verbose=0,
            )
            # Hub model has 4*N+3 dim obs
            assert hub_result["hub_model"].observation_space.shape == (4 * N + 3,)

    def test_config_json_saved_and_loadable(self):
        """config.json is saveable and loadable with expected structure."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)
            from dataclasses import asdict

            config_dict = {
                "simulation": asdict(config),
                "training": {
                    "outer_epochs": 1,
                    "landlord_steps": 100,
                    "hub_steps": 100,
                    "landlord_lr": 3e-4,
                    "hub_lr": 3e-4,
                    "batch_size": 64,
                    "num_envs": 1,
                },
                "convergence": {
                    "window": 5,
                    "reward_var_threshold": 0.01,
                    "compliance_slope_threshold": 0.005,
                    "price_cv_threshold": 0.02,
                },
            }
            config_path = save_dir / "config.json"
            with open(config_path, "w") as f:
                json.dump(config_dict, f, indent=2, default=str)

            # Reload and verify
            with open(config_path) as f:
                loaded = json.load(f)

            assert "simulation" in loaded
            assert "training" in loaded
            assert "convergence" in loaded
            assert loaded["simulation"]["num_landlords"] == N
            assert loaded["training"]["outer_epochs"] == 1


# ---------------------------------------------------------------------------
# Test: thaw_policy()
# ---------------------------------------------------------------------------

class TestThawPolicy:
    """Verify thaw_policy() re-enables training mode and gradients."""

    def test_returns_same_model(self):
        """thaw_policy() returns the same model instance for chaining."""
        model = _train_dummy_hub_model(num_landlords=3)
        freeze_policy(model)
        result = thaw_policy(model)
        assert result is model

    def test_training_mode_restored(self):
        """After thaw, policy is back in training mode."""
        model = _train_dummy_hub_model(num_landlords=3)
        freeze_policy(model)
        assert not model.policy.training
        thaw_policy(model)
        assert model.policy.training

    def test_all_params_require_grad(self):
        """After thaw, all parameters have requires_grad=True."""
        model = _train_dummy_hub_model(num_landlords=3)
        freeze_policy(model)
        thaw_policy(model)
        for name, param in model.policy.named_parameters():
            assert param.requires_grad, f"Parameter {name} still frozen after thaw"

    def test_thaw_idempotent_on_unfrozen_model(self):
        """Thawing an already-trainable model is a no-op (no error)."""
        model = _train_dummy_hub_model(num_landlords=3)
        # Model is already trainable — thaw should not raise
        thaw_policy(model)
        assert model.policy.training
        for param in model.policy.parameters():
            assert param.requires_grad

    def test_freeze_thaw_roundtrip_preserves_weights(self):
        """Freeze then thaw preserves all weight values exactly."""
        model = _train_dummy_hub_model(num_landlords=3)
        weights_before = {
            name: param.data.clone()
            for name, param in model.policy.named_parameters()
        }

        freeze_policy(model)
        thaw_policy(model)

        for name, param in model.policy.named_parameters():
            torch.testing.assert_close(
                param.data, weights_before[name],
                msg=f"Weight {name} changed after freeze->thaw roundtrip",
            )


# ---------------------------------------------------------------------------
# Test: Multi-epoch freeze -> thaw -> train cycle (P1-10)
# ---------------------------------------------------------------------------

class TestMultiEpochFreezeThawCycle:
    """Verify that models survive 2 full outer epochs of freeze/thaw/train."""

    def test_two_epoch_loop_completes(self):
        """Two outer epochs of alternating training complete without error."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        hub_model = None
        landlord_model = None

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            for epoch in range(2):
                # Phase A: freeze hub, train landlords
                hub_policy_fn = None
                if hub_model is not None:
                    hub_policy_fn = create_frozen_hub_policy(hub_model, N)

                if landlord_model is not None:
                    thaw_policy(landlord_model)

                landlord_results = train_ippo(
                    sim_config=config,
                    train_config=train_config,
                    save_dir=save_dir / f"landlord_e{epoch}",
                    verbose=0,
                    env_class=HubSpokeHousingMarketEnv,
                    env_kwargs={"hub_policy": hub_policy_fn},
                    landlord_model=landlord_model,
                )
                landlord_model = landlord_results["landlord_model"]

                # Phase B: freeze landlords, train hub
                frozen_landlord = create_frozen_landlord_policies(landlord_model)

                if hub_model is not None:
                    thaw_policy(hub_model)

                hub_results = train_hub(
                    sim_config=config,
                    frozen_landlord_policies=frozen_landlord,
                    total_timesteps=10,
                    hub_model=hub_model,
                    verbose=0,
                )
                hub_model = hub_results["hub_model"]

            # Both models should be valid PPO instances after 2 epochs
            assert isinstance(hub_model, PPO)
            assert isinstance(landlord_model, PPO)

    def test_models_trainable_in_epoch_2(self):
        """After epoch 1 freeze/thaw, both models can accumulate gradients in epoch 2."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        hub_model = None
        landlord_model = None

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # --- Epoch 0 ---
            landlord_results = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=save_dir / "l0",
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            landlord_model = landlord_results["landlord_model"]

            frozen_landlord = create_frozen_landlord_policies(landlord_model)
            hub_results = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord,
                total_timesteps=10,
                verbose=0,
            )
            hub_model = hub_results["hub_model"]

            # --- Epoch 1: thaw and retrain ---
            # Thaw landlord and verify it's trainable
            thaw_policy(landlord_model)
            for param in landlord_model.policy.parameters():
                assert param.requires_grad, "Landlord not trainable after thaw"

            hub_policy_fn = create_frozen_hub_policy(hub_model, N)
            landlord_results_2 = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=save_dir / "l1",
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": hub_policy_fn},
                landlord_model=landlord_model,
            )
            landlord_model = landlord_results_2["landlord_model"]

            # Thaw hub and verify it's trainable
            thaw_policy(hub_model)
            for param in hub_model.policy.parameters():
                assert param.requires_grad, "Hub not trainable after thaw"

            frozen_landlord_2 = create_frozen_landlord_policies(landlord_model)
            hub_results_2 = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord_2,
                total_timesteps=10,
                hub_model=hub_model,
                verbose=0,
            )
            hub_model = hub_results_2["hub_model"]

            # Both should still be valid
            assert isinstance(hub_model, PPO)
            assert isinstance(landlord_model, PPO)

    def test_weights_change_between_epochs(self):
        """Model weights actually change after retraining in epoch 2."""
        N = 3
        config = _default_config(num_landlords=N, num_steps=5)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Epoch 0: train landlord from scratch
            landlord_results = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=save_dir / "l0",
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            landlord_model = landlord_results["landlord_model"]

            # Capture weights after epoch 0
            epoch0_weights = {
                name: param.data.clone()
                for name, param in landlord_model.policy.named_parameters()
            }

            # Freeze for hub training, then thaw for epoch 1
            frozen_landlord = create_frozen_landlord_policies(landlord_model)
            hub_results = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord,
                total_timesteps=10,
                verbose=0,
            )

            # Epoch 1: thaw and retrain with more timesteps to ensure weight change
            thaw_policy(landlord_model)
            train_config_2 = TrainingConfig(episodes=4, batch_size=5, n_epochs=2)
            landlord_results_2 = train_ippo(
                sim_config=config,
                train_config=train_config_2,
                save_dir=save_dir / "l1",
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
                landlord_model=landlord_model,
            )
            landlord_model = landlord_results_2["landlord_model"]

            # At least some weights should have changed
            any_changed = False
            for name, param in landlord_model.policy.named_parameters():
                if not torch.equal(param.data, epoch0_weights[name]):
                    any_changed = True
                    break
            assert any_changed, "No weights changed after epoch 2 retraining"


# ---------------------------------------------------------------------------
# Test: Compliance edge cases (P1-11)
# ---------------------------------------------------------------------------

class TestComplianceEdgeCases:
    """Edge cases for 0% and 100% compliance scenarios."""

    def test_full_compliance_hub_reward_positive(self):
        """100% compliance with linear hub reward yields positive reward."""
        N = 3
        config = _default_config(
            num_landlords=N, num_steps=3, hub_reward_variant="linear",
        )

        # Hub recommends Hold (2); frozen landlords always Hold (2) -> 100% compliance
        def _always_hold(agent_name: str, obs: np.ndarray) -> int:
            return 2

        env = HubTrainingEnv(config=config, frozen_landlord_policies=_always_hold)
        obs, info = env.reset(seed=42)

        # Hub also recommends Hold
        total_reward = 0.0
        for _ in range(3):
            action = np.array([2] * N, dtype=np.int64)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            assert info["compliance_rate"] == pytest.approx(1.0)
            if terminated or truncated:
                break

        assert total_reward > 0.0

    def test_zero_compliance_hub_reward_zero(self):
        """0% compliance with linear hub reward yields zero reward."""
        N = 3
        config = _default_config(
            num_landlords=N, num_steps=3, hub_reward_variant="linear",
        )

        # Hub recommends Panic Cut (0); frozen landlords always Aggressive Hike (4)
        def _always_hike(agent_name: str, obs: np.ndarray) -> int:
            return 4

        env = HubTrainingEnv(config=config, frozen_landlord_policies=_always_hike)
        obs, info = env.reset(seed=42)

        for _ in range(3):
            action = np.array([0] * N, dtype=np.int64)
            obs, reward, terminated, truncated, info = env.step(action)
            assert info["compliance_rate"] == pytest.approx(0.0)
            assert reward == pytest.approx(0.0, abs=1e-6)
            if terminated or truncated:
                break

    def test_convergence_checker_handles_zero_compliance(self):
        """ConvergenceChecker accepts 0.0 compliance without error."""
        checker = ConvergenceChecker(window_size=3)
        for _ in range(5):
            checker.update(landlord_reward=1.0, compliance_rate=0.0, price_cv=0.5)
        converged, _ = checker.is_converged()
        # Should not crash; convergence depends on thresholds
        assert isinstance(converged, bool)

    def test_convergence_checker_handles_full_compliance(self):
        """ConvergenceChecker accepts 1.0 compliance without error."""
        checker = ConvergenceChecker(window_size=3)
        for _ in range(5):
            checker.update(landlord_reward=1.0, compliance_rate=1.0, price_cv=0.01)
        converged, _ = checker.is_converged()
        assert isinstance(converged, bool)


# ---------------------------------------------------------------------------
# Test: Single landlord N=1 edge case (P1-12)
# ---------------------------------------------------------------------------

class TestSingleLandlordEdgeCase:
    """Verify the full pipeline works with a single landlord (N=1)."""

    def test_hub_training_env_with_n1(self):
        """HubTrainingEnv works correctly with N=1."""
        config = _default_config(num_landlords=1, num_steps=3)

        def _always_hold(agent_name: str, obs: np.ndarray) -> int:
            return 2

        env = HubTrainingEnv(config=config, frozen_landlord_policies=_always_hold)
        obs, info = env.reset(seed=42)

        # Hub obs shape = 4*1 + 3 = 7
        assert obs.shape == (7,)
        # Action space = MultiDiscrete([5])
        assert env.action_space.shape == (1,)

        action = np.array([2], dtype=np.int64)
        obs, reward, terminated, truncated, info = env.step(action)
        assert isinstance(reward, float)

    def test_hub_spoke_env_with_n1(self):
        """HubSpokeHousingMarketEnv works correctly with N=1."""
        config = _default_config(num_landlords=1, num_steps=3, num_tenants=20)
        env = HubSpokeHousingMarketEnv(config=config, hub_policy=None)
        obs, _ = env.reset(seed=42)

        assert len(env.agents) == 1
        assert obs["landlord_0"].shape == (4,)

        actions = {"landlord_0": 2}
        obs, rewards, terminated, truncated, infos = env.step(actions)
        assert "landlord_0" in rewards

    def test_one_epoch_with_n1(self):
        """Full one-epoch two-level training works with N=1."""
        config = _default_config(num_landlords=1, num_steps=5, num_tenants=20)
        train_config = TrainingConfig(episodes=2, batch_size=5, n_epochs=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Train landlord
            landlord_results = train_ippo(
                sim_config=config,
                train_config=train_config,
                save_dir=save_dir,
                verbose=0,
                env_class=HubSpokeHousingMarketEnv,
                env_kwargs={"hub_policy": None},
            )
            landlord_model = landlord_results["landlord_model"]

            # Train hub
            frozen_landlord = create_frozen_landlord_policies(landlord_model)
            hub_results = train_hub(
                sim_config=config,
                frozen_landlord_policies=frozen_landlord,
                total_timesteps=10,
                verbose=0,
            )

            assert isinstance(hub_results["hub_model"], PPO)
            # Hub model action space should be MultiDiscrete([5]) for N=1
            assert hub_results["hub_model"].action_space.shape == (1,)

    def test_evaluate_epoch_with_n1(self):
        """_evaluate_epoch works with N=1 and returns valid metrics."""
        config = _default_config(num_landlords=1, num_steps=5, num_tenants=20)

        hub_model = _train_dummy_hub_model(num_landlords=1)
        landlord_model = _train_dummy_landlord_model()

        metrics = _evaluate_epoch(config, hub_model, landlord_model)

        assert isinstance(metrics["compliance_rate"], float)
        assert isinstance(metrics["mean_price"], float)
        assert isinstance(metrics["price_cv"], float)
        assert isinstance(metrics["vacancy_rate"], float)
        # With N=1, cross-landlord CV should be 0 (no dispersion with 1 landlord)
        assert metrics["price_cv"] == pytest.approx(0.0, abs=1e-4)
