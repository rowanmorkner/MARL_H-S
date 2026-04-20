"""
Tests for the evaluation pipeline and DB schema.

Covers:
  - DuckDB experiment_panel table creation and insert_panel_rows
  - Core analysis metric: Lerner Index
  - run_experiment with tiny dummy models (shared-weights smoke)

Run with: pytest tests/test_experiment_pipeline.py -v
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gymnasium import Env
from gymnasium.spaces import Box, Discrete
from stable_baselines3 import PPO

from src.analysis.metrics import compute_lerner_index
from src.config import SimulationConfig
from src.db import get_db, init_schema, insert_panel_rows


class _DummyLandlordEnv(Env):
    """Minimal single-agent env matching landlord obs/action spaces."""

    def __init__(self, obs_dim: int = 5):
        super().__init__()
        self.observation_space = Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = Discrete(5)
        self._step = 0

    def reset(self, seed=None, options=None):
        self._step = 0
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, 0.0, False, self._step >= 10, {}


def _train_dummy_landlord_model(tmpdir: str, obs_dim: int = 5) -> str:
    env = _DummyLandlordEnv(obs_dim=obs_dim)
    model = PPO("MlpPolicy", env, n_steps=10, batch_size=10, n_epochs=1, device="cpu")
    model.learn(total_timesteps=20)
    path = str(Path(tmpdir) / "landlord_model")
    model.save(path)
    return path + ".zip"


class TestExperimentPanelDB:
    """Test experiment_panel table creation and insert."""

    def test_create_table(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.duckdb"
            conn = get_db(db_path)
            init_schema(conn)

            tables = conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_name = 'experiment_panel'"
            ).fetchall()
            assert len(tables) == 1

            cols = {
                r[0] for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'experiment_panel'"
                ).fetchall()
            }
            assert "policy_mode" in cols
            assert "condition" not in cols
            conn.close()

    def test_insert_and_query(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.duckdb"
            conn = get_db(db_path)
            init_schema(conn)

            rows = [
                ("test_exp", 0, 0, 0, "shared",
                 1000.0, 0.9, 900.0, 200.0, 0.05, 1000.0,
                 3, 0.1, None, None, 2, None, None, 5, 42),
                ("test_exp", 0, 0, 0, "independent",
                 1020.0, 0.88, 880.0, 180.0, 0.06, 1020.0,
                 2, 0.12, None, None, 3, None, None, 5, 42),
                ("test_exp", 0, 0, 0, "rule_based",
                 950.0, 0.92, 920.0, 220.0, 0.04, 950.0,
                 4, 0.08, None, None, 1, None, None, 5, 42),
            ]
            insert_panel_rows(conn, rows)

            count = conn.execute("SELECT COUNT(*) FROM experiment_panel").fetchone()
            assert count is not None and count[0] == 3

            modes = {
                r[0] for r in conn.execute(
                    "SELECT DISTINCT policy_mode FROM experiment_panel"
                ).fetchall()
            }
            assert modes == {"shared", "independent", "rule_based"}
            conn.close()

    def test_insert_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.duckdb"
            conn = get_db(db_path)
            init_schema(conn)
            insert_panel_rows(conn, [])
            count = conn.execute("SELECT COUNT(*) FROM experiment_panel").fetchone()
            assert count is not None and count[0] == 0
            conn.close()


class TestLernerIndex:
    """Test compute_lerner_index."""

    def test_basic(self):
        prices = pd.Series([1000.0, 500.0, 350.0])
        mc = 350.0
        lerner = compute_lerner_index(prices, mc)
        np.testing.assert_allclose(lerner.values, [0.65, 0.30, 0.0], atol=1e-6)

    def test_zero_price(self):
        prices = pd.Series([0.0, 1000.0])
        mc = 350.0
        lerner = compute_lerner_index(prices, mc)
        assert np.isnan(lerner.iloc[0])
        assert not np.isnan(lerner.iloc[1])


class TestRunExperiment:
    """Integration test for run_experiment with tiny dummy models."""

    def test_shared_plus_rule_baseline(self):
        """
        With policy_mode='shared' and run_rule_baseline=True:
          2 episodes * 10 steps * 3 landlords * 2 modes = 120 rows.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            N = 3
            model_path = _train_dummy_landlord_model(tmpdir, obs_dim=5)

            config = SimulationConfig(
                num_tenants=30, num_landlords=N, num_steps=10, seed=42,
            )

            from src.evaluation import run_experiment
            db_path = Path(tmpdir) / "test.duckdb"
            total_rows = run_experiment(
                model_path=model_path,
                config=config,
                policy_mode="shared",
                episodes=2,
                experiment_id="test_exp",
                db_path=db_path,
                base_seed=100,
                run_rule_baseline=True,
            )
            assert total_rows == 120

            conn = get_db(db_path)
            init_schema(conn)

            shared_count = conn.execute(
                "SELECT COUNT(*) FROM experiment_panel WHERE policy_mode = 'shared'"
            ).fetchone()
            rule_count = conn.execute(
                "SELECT COUNT(*) FROM experiment_panel WHERE policy_mode = 'rule_based'"
            ).fetchone()
            assert shared_count is not None and shared_count[0] == 60
            assert rule_count is not None and rule_count[0] == 60
            conn.close()
