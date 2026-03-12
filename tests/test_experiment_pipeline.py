"""
Tests for the Phase 4.0.1 diagnostic evaluation pipeline.

Covers:
  - DuckDB experiment_panel table creation and insert_panel_rows
  - New analysis metrics: Lerner Index, compliance rate, price premium
  - run_experiment paired evaluation with tiny dummy models
  - diagnostic_report generation from synthetic panel data

Run with: pytest tests/test_experiment_pipeline.py -v
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gymnasium import Env
from gymnasium.spaces import Box, Discrete, MultiDiscrete
from stable_baselines3 import PPO

from src.analysis.metrics import (
    compute_compliance_rate,
    compute_lerner_index,
    compute_price_premium,
)
from src.config import SimulationConfig
from src.db import get_db, init_schema, insert_panel_rows


# ---------------------------------------------------------------------------
# Helpers: dummy models for fast integration tests
# ---------------------------------------------------------------------------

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


class _DummyHubEnv(Env):
    """Minimal single-agent env matching Hub obs/action spaces."""

    def __init__(self, num_landlords: int):
        super().__init__()
        self.observation_space = Box(
            low=0.0, high=1.0,
            shape=(4 * num_landlords + 3,),
            dtype=np.float32,
        )
        self.action_space = MultiDiscrete([5] * num_landlords)
        self._step = 0

    def reset(self, seed=None, options=None):
        self._step = 0
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, 0.0, False, self._step >= 10, {}


def _train_dummy_landlord_model(tmpdir: str, obs_dim: int = 5) -> str:
    """Train a minimal landlord PPO model and return its path."""
    env = _DummyLandlordEnv(obs_dim=obs_dim)
    model = PPO("MlpPolicy", env, n_steps=10, batch_size=10, n_epochs=1, device="cpu")
    model.learn(total_timesteps=20)
    path = str(Path(tmpdir) / "landlord_model")
    model.save(path)
    return path + ".zip"


def _train_dummy_hub_model(tmpdir: str, num_landlords: int) -> str:
    """Train a minimal hub PPO model and return its path."""
    env = _DummyHubEnv(num_landlords)
    model = PPO("MlpPolicy", env, n_steps=10, batch_size=10, n_epochs=1, device="cpu")
    model.learn(total_timesteps=20)
    path = str(Path(tmpdir) / "hub_model")
    model.save(path)
    return path + ".zip"


# ---------------------------------------------------------------------------
# Tests: DuckDB experiment_panel
# ---------------------------------------------------------------------------

class TestExperimentPanelDB:
    """Test experiment_panel table creation and insert."""

    def test_create_table(self):
        """init_schema creates experiment_panel table."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.duckdb"
            conn = get_db(db_path)
            init_schema(conn)

            # Table should exist
            tables = conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_name = 'experiment_panel'"
            ).fetchall()
            assert len(tables) == 1
            conn.close()

    def test_insert_and_query(self):
        """insert_panel_rows writes rows that can be queried back."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.duckdb"
            conn = get_db(db_path)
            init_schema(conn)

            rows = [
                ("test_exp", 0, 0, 0, "control",
                 1000.0, 0.9, 900.0, 200.0, 0.05, 1000.0,
                 3, 0.1, None, None, 2, None, None, 5, 42),
                ("test_exp", 0, 0, 0, "treatment",
                 1050.0, 0.85, 850.0, 150.0, 0.07, 1050.0,
                 2, 0.15, 3, 1102.5, 3, True, 0.5, 5, 42),
            ]
            insert_panel_rows(conn, rows)

            count = conn.execute("SELECT COUNT(*) FROM experiment_panel").fetchone()
            assert count is not None
            assert count[0] == 2

            # Check control row has null hub columns
            ctrl = conn.execute(
                "SELECT hub_recommendation_action, complied FROM experiment_panel "
                "WHERE condition = 'control'"
            ).fetchone()
            assert ctrl is not None
            assert ctrl[0] is None  # hub_recommendation_action
            assert ctrl[1] is None  # complied

            conn.close()

    def test_insert_empty(self):
        """insert_panel_rows with empty list is a no-op."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.duckdb"
            conn = get_db(db_path)
            init_schema(conn)
            insert_panel_rows(conn, [])
            count = conn.execute("SELECT COUNT(*) FROM experiment_panel").fetchone()
            assert count is not None
            assert count[0] == 0
            conn.close()


# ---------------------------------------------------------------------------
# Tests: New metrics
# ---------------------------------------------------------------------------

class TestLernerIndex:
    """Test compute_lerner_index."""

    def test_basic(self):
        """Lerner Index for a known price/MC pair."""
        prices = pd.Series([1000.0, 500.0, 350.0])
        mc = 350.0
        lerner = compute_lerner_index(prices, mc)
        # (1000-350)/1000 = 0.65, (500-350)/500 = 0.30, (350-350)/350 = 0.0
        np.testing.assert_allclose(lerner.values, [0.65, 0.30, 0.0], atol=1e-6)

    def test_zero_price(self):
        """Zero price produces NaN (not ZeroDivisionError)."""
        prices = pd.Series([0.0, 1000.0])
        mc = 350.0
        lerner = compute_lerner_index(prices, mc)
        assert np.isnan(lerner.iloc[0])
        assert not np.isnan(lerner.iloc[1])


class TestComplianceRate:
    """Test compute_compliance_rate."""

    def test_basic(self):
        """Compliance rate matches expected value."""
        df = pd.DataFrame({
            "condition": ["treatment"] * 4 + ["control"] * 2,
            "complied": [True, True, False, True, None, None],
        })
        rate = compute_compliance_rate(df)
        assert rate == pytest.approx(0.75)

    def test_no_treatment(self):
        """Returns NaN when no treatment rows exist."""
        df = pd.DataFrame({
            "condition": ["control", "control"],
            "complied": [None, None],
        })
        rate = compute_compliance_rate(df)
        assert np.isnan(rate)


class TestPricePremium:
    """Test compute_price_premium."""

    def test_positive_premium(self):
        """Treatment higher than control yields positive premium."""
        df = pd.DataFrame({
            "condition": ["control", "control", "treatment", "treatment"],
            "price": [1000.0, 1000.0, 1100.0, 1100.0],
        })
        premium = compute_price_premium(df)
        assert premium == pytest.approx(0.10)

    def test_no_control(self):
        """Returns NaN when no control rows exist."""
        df = pd.DataFrame({
            "condition": ["treatment", "treatment"],
            "price": [1100.0, 1100.0],
        })
        premium = compute_price_premium(df)
        assert np.isnan(premium)


# ---------------------------------------------------------------------------
# Tests: run_experiment integration (requires training dummy models)
# ---------------------------------------------------------------------------

class TestRunExperiment:
    """Integration test for run_experiment with tiny dummy models."""

    def test_paired_evaluation(self):
        """
        run_experiment produces correct row count with matched-seed episodes.

        Uses N=3 landlords, 2 episodes, 10 steps.
        Expected: 2 episodes * 10 steps * 3 landlords * 2 conditions = 120 rows.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            N = 3
            # Train dummy control model (5-dim obs for HousingMarketEnv)
            control_path = _train_dummy_landlord_model(tmpdir, obs_dim=5)

            # Train dummy treatment models (4-dim obs for HubSpokeHousingMarketEnv
            # with default hub_info_advantage=True)
            treatment_dir = Path(tmpdir) / "treatment"
            treatment_dir.mkdir()

            # Landlord model for treatment (4-dim obs)
            ll_env = _DummyLandlordEnv(obs_dim=4)
            ll_model = PPO("MlpPolicy", ll_env, n_steps=10, batch_size=10, n_epochs=1, device="cpu")
            ll_model.learn(total_timesteps=20)
            ll_model.save(str(treatment_dir / "landlord_model"))

            # Hub model
            hub_path = _train_dummy_hub_model(tmpdir, num_landlords=N)
            import shutil
            shutil.copy(hub_path, str(treatment_dir / "hub_model.zip"))

            # Build config
            config = SimulationConfig(
                num_tenants=30, num_landlords=N, num_steps=10, seed=42,
            )

            # Run experiment
            from src.scripts.run_experiment import run_experiment
            db_path = Path(tmpdir) / "test.duckdb"
            total_rows = run_experiment(
                control_model_path=control_path,
                treatment_dir=str(treatment_dir),
                config=config,
                episodes=2,
                experiment_id="test_exp",
                db_path=db_path,
                base_seed=100,
            )

            # 2 episodes * 10 steps * 3 landlords * 2 conditions = 120
            assert total_rows == 120

            # Verify DB contents
            conn = get_db(db_path)
            init_schema(conn)

            # Check condition split
            ctrl_count = conn.execute(
                "SELECT COUNT(*) FROM experiment_panel WHERE condition = 'control'"
            ).fetchone()
            treat_count = conn.execute(
                "SELECT COUNT(*) FROM experiment_panel WHERE condition = 'treatment'"
            ).fetchone()
            assert ctrl_count is not None and ctrl_count[0] == 60
            assert treat_count is not None and treat_count[0] == 60

            # Treatment rows should have non-null hub columns
            hub_nulls = conn.execute(
                "SELECT COUNT(*) FROM experiment_panel "
                "WHERE condition = 'treatment' AND hub_recommendation_action IS NULL"
            ).fetchone()
            assert hub_nulls is not None and hub_nulls[0] == 0

            conn.close()


# ---------------------------------------------------------------------------
# Tests: diagnostic report generation
# ---------------------------------------------------------------------------

class TestDiagnosticReport:
    """Test diagnostic report generation from synthetic data."""

    def test_report_from_synthetic_data(self):
        """generate_report produces readable output with go/no-go signals."""
        from src.scripts.archive.diagnostic_report import generate_report

        # Build synthetic panel DataFrame
        n_landlords = 3
        n_steps = 10
        n_episodes = 2
        rows = []

        for ep in range(n_episodes):
            for t in range(n_steps):
                for ll in range(n_landlords):
                    # Control row
                    rows.append({
                        "experiment_id": "test",
                        "episode_id": ep,
                        "timestep": t,
                        "landlord_id": ll,
                        "condition": "control",
                        "price": 1000.0 + t * 5,
                        "occupancy": 0.9,
                        "revenue": 900.0,
                        "profit": 200.0,
                        "vacancy_rate": 0.05,
                        "market_mean_price": 1000.0 + t * 5,
                        "moves": 3,
                        "expiry_risk": 0.1,
                        "hub_recommendation_action": None,
                        "hub_recommended_price": None,
                        "landlord_action": 2,
                        "complied": None,
                        "hub_reward": None,
                        "num_landlords": n_landlords,
                        "seed": 42 + ep,
                    })
                    # Treatment row (higher prices, some compliance)
                    complied = (t + ll) % 3 != 0  # ~66% compliance
                    rows.append({
                        "experiment_id": "test",
                        "episode_id": ep,
                        "timestep": t,
                        "landlord_id": ll,
                        "condition": "treatment",
                        "price": 1050.0 + t * 7,
                        "occupancy": 0.85,
                        "revenue": 850.0,
                        "profit": 150.0,
                        "vacancy_rate": 0.07,
                        "market_mean_price": 1050.0 + t * 7,
                        "moves": 2,
                        "expiry_risk": 0.15,
                        "hub_recommendation_action": (t + ll) % 5,
                        "hub_recommended_price": 1100.0,
                        "landlord_action": (t + ll) % 5 if complied else 2,
                        "complied": complied,
                        "hub_reward": 0.3 + t * 0.01,
                        "num_landlords": n_landlords,
                        "seed": 42 + ep,
                    })

        panel_df = pd.DataFrame(rows)
        report = generate_report(panel_df, marginal_cost=350.0)

        # Report should contain key sections
        assert "DIAGNOSTIC" in report
        assert "Mean Price" in report
        assert "Lerner Index" in report
        assert "Compliance Rate" in report
        assert "Hub Action Distribution" in report
        assert "GO / NO-GO" in report
        # Should have a verdict
        assert "Verdict:" in report

    def test_empty_data(self):
        """generate_report handles empty DataFrame gracefully."""
        from src.scripts.archive.diagnostic_report import generate_report

        report = generate_report(pd.DataFrame())
        assert "No data" in report
