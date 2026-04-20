"""
Smoke tests for independent-weights IPPO training mode.

Covers the new SimulationConfig.policy_mode axis: "shared" (one PPO across N
landlords, existing default) vs "independent" (N separate PPO models, one
per landlord). Uses a tiny config so the whole file runs in seconds.

Run with: pytest tests/test_independent_ippo.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

from src.config import SimulationConfig, TrainingConfig
from src.training import train_ippo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

N_LANDLORDS = 2


def _tiny_configs(policy_mode: str) -> tuple[SimulationConfig, TrainingConfig]:
    """Build a minimal sim + train config that trains in a few seconds."""
    sim = SimulationConfig(
        num_landlords=N_LANDLORDS,
        num_tenants=100,
        num_steps=20,
        seed=0,
        policy_mode=policy_mode,
    )
    train = TrainingConfig(
        episodes=2,
        learning_rate=3e-4,
        batch_size=32,
        n_epochs=1,
    )
    return sim, train


def _first_layer_weights(model: PPO) -> np.ndarray:
    """Return a flat copy of the policy's first linear layer weights."""
    for param in model.policy.parameters():
        if param.ndim >= 2:
            return param.detach().cpu().numpy().copy().ravel()
    raise AssertionError("No 2D parameter found in policy")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_shared_mode_returns_single_model(tmp_path: Path) -> None:
    """Shared mode returns a single PPO instance in landlord_model."""
    sim, train = _tiny_configs("shared")
    result = train_ippo(
        sim_config=sim,
        train_config=train,
        save_dir=tmp_path,
        num_vec_envs=1,
        dashboard=False,
    )
    model = result["landlord_model"]
    assert isinstance(model, PPO)
    assert not isinstance(model, list)


def test_independent_mode_returns_n_models(tmp_path: Path) -> None:
    """Independent mode returns a list of N PPO instances."""
    sim, train = _tiny_configs("independent")
    result = train_ippo(
        sim_config=sim,
        train_config=train,
        save_dir=tmp_path,
        num_vec_envs=1,
        dashboard=False,
    )
    models = result["landlord_model"]
    assert isinstance(models, list)
    assert len(models) == N_LANDLORDS
    assert all(isinstance(m, PPO) for m in models)


def test_independent_models_have_distinct_weights(tmp_path: Path) -> None:
    """The N independent models are separate instances with distinct weights."""
    sim, train = _tiny_configs("independent")
    result = train_ippo(
        sim_config=sim,
        train_config=train,
        save_dir=tmp_path,
        num_vec_envs=1,
        dashboard=False,
    )
    models = result["landlord_model"]
    assert len(models) >= 2

    # Distinct Python objects (not aliases)
    assert models[0] is not models[1]

    # Distinct first-layer weights (different random inits + independent updates)
    w0 = _first_layer_weights(models[0])
    w1 = _first_layer_weights(models[1])
    assert w0.shape == w1.shape
    assert not np.allclose(w0, w1)


def test_independent_training_saves_n_files(tmp_path: Path) -> None:
    """Independent mode writes one ippo_landlord_{i}.zip per agent, no shared file."""
    sim, train = _tiny_configs("independent")
    train_ippo(
        sim_config=sim,
        train_config=train,
        save_dir=tmp_path,
        num_vec_envs=1,
        dashboard=False,
    )

    for i in range(N_LANDLORDS):
        assert (tmp_path / f"ippo_landlord_{i}.zip").exists(), (
            f"expected per-landlord model ippo_landlord_{i}.zip"
        )

    assert not (tmp_path / "ippo_model.zip").exists(), (
        "shared-mode artifact ippo_model.zip should not exist in independent mode"
    )


def test_shared_training_still_saves_single_file(tmp_path: Path) -> None:
    """Regression: shared mode still produces a single ippo_model.zip."""
    sim, train = _tiny_configs("shared")
    train_ippo(
        sim_config=sim,
        train_config=train,
        save_dir=tmp_path,
        num_vec_envs=1,
        dashboard=False,
    )
    assert (tmp_path / "ippo_model.zip").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
