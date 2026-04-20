"""
DuckDB data layer for simulation results.

Replaces the CSV pipeline with direct database ingestion.
Data flows: simulation -> DuckDB -> plots.

Usage:
    from src.db import get_db, init_schema, create_run, insert_market_rows
    conn = get_db()
    init_schema(conn)
    run_id = create_run(conn, "occ", 1, config, "OccupancyRuleAgent")
"""

from pathlib import Path
from typing import Optional

import duckdb

from .config import SimulationConfig

_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_DB_PATH = _PROJECT_ROOT / "results" / "experiments.duckdb"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        INTEGER PRIMARY KEY,
    run_name      TEXT NOT NULL,
    run_number    INTEGER NOT NULL,
    agent_type    TEXT,
    episodes      INTEGER,
    num_landlords INTEGER,
    num_tenants   INTEGER,
    num_steps     INTEGER,
    initial_rent  REAL,
    avg_income    REAL,
    marginal_cost REAL,
    moving_cost   REAL,
    affordability_ratio    REAL,
    logit_temperature      REAL,
    lease_term    INTEGER,
    excess_supply REAL,
    price_sensitivity      REAL,
    outside_option_quality REAL,
    outside_option_cost    REAL,
    incumbency_bonus       REAL,
    soft_affordability_threshold REAL,
    burden_steepness       REAL,
    brand_pref_weight      REAL,
    brand_pref_income_corr REAL,
    brand_pref_noise       REAL,
    quality_baseline       REAL,
    seed          INTEGER,
    ingested_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(run_name, run_number)
);

-- Experiment panel: landlord-month granularity data from evaluation episodes.
-- policy_mode is one of: "shared", "independent", "rule_based".
CREATE TABLE IF NOT EXISTS experiment_panel (
    experiment_id            TEXT,
    episode_id               INTEGER,
    timestep                 INTEGER,
    landlord_id              INTEGER,
    policy_mode              TEXT,
    price                    DOUBLE,
    occupancy                DOUBLE,
    revenue                  DOUBLE,
    profit                   DOUBLE,
    vacancy_rate             DOUBLE,
    market_mean_price        DOUBLE,
    moves                    INTEGER,
    expiry_risk              DOUBLE,
    hub_recommendation_action INTEGER,
    hub_recommended_price    DOUBLE,
    landlord_action          INTEGER,
    complied                 DOUBLE,
    hub_reward               DOUBLE,
    num_landlords            INTEGER,
    seed                     INTEGER
);

-- REVIEW(perf): No indexes on market_history or tenant_history — queries filtering by
-- run_id + timestep will full-scan. Add: CREATE INDEX idx_mh_run ON market_history(run_id, timestep);
CREATE TABLE IF NOT EXISTS market_history (
    run_id              INTEGER REFERENCES runs(run_id),
    timestep            INTEGER,
    landlord_id         SMALLINT,
    price               REAL,
    occupancy           REAL,
    revenue             REAL,
    moves               INTEGER,
    vacancies           INTEGER,
    market_vacancy_rate REAL
);

CREATE TABLE IF NOT EXISTS tenant_history (
    run_id       INTEGER REFERENCES runs(run_id),
    timestep     INTEGER,
    tenant_id    INTEGER,
    income       REAL,
    current_rent REAL,
    landlord_id  SMALLINT,
    lease_timer  SMALLINT,
    brand_pref   REAL,
    commute_cost REAL
);

-- Experiment tenant snapshots: full tenant state at every timestep during eval.
-- Joins to experiment_panel on (experiment_id, episode_id, policy_mode, timestep).
CREATE TABLE IF NOT EXISTS experiment_tenant_snapshot (
    experiment_id TEXT,
    episode_id    INTEGER,
    policy_mode   TEXT,
    timestep      INTEGER,
    tenant_id     INTEGER,
    income        REAL,
    current_rent  REAL,
    landlord_id   SMALLINT,
    lease_timer   SMALLINT,
    brand_pref    REAL,
    commute_cost  REAL,
    elasticity    REAL
);

-- Run configs: maps experiment_id to all swept economic parameters.
-- One row per experiment. Joined with experiment_panel in R for regressions.
CREATE TABLE IF NOT EXISTS run_configs (
    experiment_id            TEXT PRIMARY KEY,
    policy_mode              TEXT,
    num_landlords            INTEGER,
    num_tenants              INTEGER,
    num_steps                INTEGER,
    initial_rent             DOUBLE,
    marginal_cost            DOUBLE,
    moving_cost              DOUBLE,
    lease_term_months        INTEGER,
    excess_supply_ratio      DOUBLE,
    price_sensitivity        DOUBLE,
    incumbency_bonus         DOUBLE,
    outside_option_quality   DOUBLE,
    outside_option_cost      DOUBLE,
    soft_affordability_threshold DOUBLE,
    burden_steepness         DOUBLE,
    brand_pref_weight        DOUBLE,
    quality_baseline         DOUBLE,
    city                     TEXT,
    seed                     INTEGER
);

CREATE TABLE IF NOT EXISTS summary_stats (
    run_id                INTEGER PRIMARY KEY REFERENCES runs(run_id),
    mean_markup           REAL,
    hhi                   REAL,
    avg_price_correlation REAL,
    homeless_count        INTEGER,
    homeless_rate         REAL,
    mean_rent_burden      REAL,
    pct_cost_burdened     REAL,
    convergence_step      INTEGER,
    total_moves           INTEGER
);
"""


# REVIEW(zen): Returns an unclosed connection with no context manager — easy to leak.
# Consider returning a contextmanager or documenting the caller's close() obligation.
def get_db(path: Optional[Path] = None) -> duckdb.DuckDBPyConnection:
    """Open (or create) a DuckDB connection. Default: data/marl.duckdb."""
    db_path = path or _DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create all tables and sequences if they don't exist."""
    for statement in _SCHEMA_SQL.strip().split(";"):
        statement = statement.strip()
        if statement:
            conn.execute(statement)

    # Migrations for existing databases
    conn.execute("ALTER TABLE runs ADD COLUMN IF NOT EXISTS brand_pref_income_corr REAL")
    conn.execute("ALTER TABLE runs ADD COLUMN IF NOT EXISTS brand_pref_noise REAL")

    # Rename `condition` → `policy_mode` on panel tables if an older DB is
    # opened. Harmless no-op on fresh schemas. CREATE TABLE IF NOT EXISTS
    # above would have skipped an existing table with the old column.
    for table in ("experiment_panel", "experiment_tenant_snapshot"):
        cols = {
            r[0] for r in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = ?", [table],
            ).fetchall()
        }
        if "condition" in cols and "policy_mode" not in cols:
            conn.execute(
                f"ALTER TABLE {table} RENAME COLUMN condition TO policy_mode"
            )

    # run_configs may predate the policy_mode column.
    conn.execute("ALTER TABLE run_configs ADD COLUMN IF NOT EXISTS policy_mode TEXT")

    # Sequence for atomic run_id generation (avoids TOCTOU race).
    conn.execute("CREATE SEQUENCE IF NOT EXISTS seq_run_id START 1")
    # Advance sequence past any existing run_ids (handles pre-existing databases).
    row = conn.execute("SELECT COALESCE(MAX(run_id), 0) FROM runs").fetchone()
    assert row is not None, "COALESCE query must return a row"
    max_id = row[0]
    if max_id > 0:
        # Drain the sequence up to max_id so next value is max_id + 1
        row = conn.execute("SELECT nextval('seq_run_id')").fetchone()
        assert row is not None, "nextval query must return a row"
        current = row[0]
        while current <= max_id:
            row = conn.execute("SELECT nextval('seq_run_id')").fetchone()
            assert row is not None, "nextval query must return a row"
            current = row[0]


def config_to_dict(config: SimulationConfig) -> dict:
    """Extract all config params relevant to the runs table."""
    return {
        "num_landlords": config.num_landlords,
        "num_tenants": config.num_tenants,
        "num_steps": config.num_steps,
        "initial_rent": config.initial_rent,
        "avg_income": config.avg_yearly_income,
        "marginal_cost": config.marginal_cost,
        "moving_cost": config.moving_cost,
        "affordability_ratio": config.affordability_ratio,
        "logit_temperature": config.logit_temperature,
        "lease_term": config.lease_term_months,
        "excess_supply": config.excess_supply_ratio,
        "price_sensitivity": config.price_sensitivity,
        "outside_option_quality": config.outside_option_quality,
        "outside_option_cost": config.outside_option_cost,
        "incumbency_bonus": config.incumbency_bonus,
        "soft_affordability_threshold": config.soft_affordability_threshold,
        "burden_steepness": config.burden_steepness,
        "brand_pref_weight": config.brand_pref_weight,
        "brand_pref_income_corr": config.brand_pref_income_corr,
        "brand_pref_noise": config.brand_pref_noise,
        "quality_baseline": config.quality_baseline,
        "seed": config.seed,
    }


def create_run(
    conn: duckdb.DuckDBPyConnection,
    run_name: str,
    run_number: int,
    config: SimulationConfig,
    agent_type: str,
    episodes: Optional[int] = None,
) -> int:
    """Insert a new run record and return its run_id.

    Uses a DuckDB sequence to generate unique run_ids atomically,
    avoiding TOCTOU races with concurrent inserts.
    """
    params = config_to_dict(config)

    # Atomically get next run_id from sequence (created by init_schema)
    row = conn.execute("SELECT nextval('seq_run_id')").fetchone()
    assert row is not None, "nextval query must return a row"
    run_id = row[0]

    conn.execute(
        """
        INSERT INTO runs (
            run_id, run_name, run_number, agent_type, episodes,
            num_landlords, num_tenants, num_steps, initial_rent, avg_income,
            marginal_cost, moving_cost, affordability_ratio, logit_temperature,
            lease_term, excess_supply, price_sensitivity, outside_option_quality,
            outside_option_cost, incumbency_bonus, soft_affordability_threshold,
            burden_steepness, brand_pref_weight, brand_pref_income_corr,
            brand_pref_noise, quality_baseline, seed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            run_id, run_name, run_number, agent_type, episodes,
            params["num_landlords"], params["num_tenants"], params["num_steps"],
            params["initial_rent"], params["avg_income"], params["marginal_cost"],
            params["moving_cost"], params["affordability_ratio"],
            params["logit_temperature"], params["lease_term"],
            params["excess_supply"], params["price_sensitivity"],
            params["outside_option_quality"], params["outside_option_cost"],
            params["incumbency_bonus"], params["soft_affordability_threshold"],
            params["burden_steepness"], params["brand_pref_weight"],
            params["brand_pref_income_corr"], params["brand_pref_noise"],
            params["quality_baseline"], params["seed"],
        ],
    )
    return run_id


def insert_market_rows(
    conn: duckdb.DuckDBPyConnection,
    run_id: int,
    rows: list[tuple],
) -> None:
    """Batch insert market history rows.

    Each row: (timestep, landlord_id, price, occupancy, revenue, moves, vacancies, market_vacancy_rate)
    """
    if not rows:
        return
    import pandas as pd

    columns = [
        "run_id", "timestep", "landlord_id", "price", "occupancy",
        "revenue", "moves", "vacancies", "market_vacancy_rate",
    ]
    full_rows = [(run_id, *row) for row in rows]
    df = pd.DataFrame(full_rows, columns=columns)
    conn.execute("INSERT INTO market_history SELECT * FROM df")


def insert_tenant_rows(
    conn: duckdb.DuckDBPyConnection,
    run_id: int,
    rows: list[tuple],
) -> None:
    """Batch insert tenant history rows.

    Each row: (timestep, tenant_id, income, current_rent, landlord_id, lease_timer, brand_pref, commute_cost)
    """
    if not rows:
        return
    import pandas as pd

    columns = [
        "run_id", "timestep", "tenant_id", "income", "current_rent",
        "landlord_id", "lease_timer", "brand_pref", "commute_cost",
    ]
    full_rows = [(run_id, *row) for row in rows]
    df = pd.DataFrame(full_rows, columns=columns)
    conn.execute("INSERT INTO tenant_history SELECT * FROM df")


def insert_panel_rows(
    conn: duckdb.DuckDBPyConnection,
    rows: list[tuple],
) -> None:
    """Batch insert experiment panel rows.

    Each row tuple must match the experiment_panel column order:
      (experiment_id, episode_id, timestep, landlord_id, policy_mode,
       price, occupancy, revenue, profit, vacancy_rate, market_mean_price,
       moves, expiry_risk, hub_recommendation_action, hub_recommended_price,
       landlord_action, complied, hub_reward, num_landlords, seed)

    policy_mode ∈ {"shared", "independent", "rule_based"}.
    """
    if not rows:
        return
    import pandas as pd

    columns = [
        "experiment_id", "episode_id", "timestep", "landlord_id", "policy_mode",
        "price", "occupancy", "revenue", "profit", "vacancy_rate",
        "market_mean_price", "moves", "expiry_risk",
        "hub_recommendation_action", "hub_recommended_price",
        "landlord_action", "complied", "hub_reward",
        "num_landlords", "seed",
    ]
    df = pd.DataFrame(rows, columns=columns)
    conn.execute("INSERT INTO experiment_panel SELECT * FROM df")


def insert_tenant_snapshot_rows(
    conn: duckdb.DuckDBPyConnection,
    rows: list[tuple],
) -> None:
    """Batch insert experiment tenant snapshot rows.

    Each row: (experiment_id, episode_id, policy_mode, timestep, tenant_id,
               income, current_rent, landlord_id, lease_timer, brand_pref,
               commute_cost, elasticity)
    """
    if not rows:
        return
    import pandas as pd

    columns = [
        "experiment_id", "episode_id", "policy_mode", "timestep", "tenant_id",
        "income", "current_rent", "landlord_id", "lease_timer",
        "brand_pref", "commute_cost", "elasticity",
    ]
    df = pd.DataFrame(rows, columns=columns)
    conn.execute("INSERT INTO experiment_tenant_snapshot SELECT * FROM df")


def insert_run_config(
    conn: duckdb.DuckDBPyConnection,
    experiment_id: str,
    config: SimulationConfig,
) -> None:
    """Insert run config for joining with panel data in analysis."""
    conn.execute(
        """
        INSERT OR REPLACE INTO run_configs (
            experiment_id, policy_mode, num_landlords, num_tenants, num_steps,
            initial_rent, marginal_cost, moving_cost, lease_term_months,
            excess_supply_ratio, price_sensitivity, incumbency_bonus,
            outside_option_quality, outside_option_cost,
            soft_affordability_threshold, burden_steepness,
            brand_pref_weight, quality_baseline, city, seed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            experiment_id,
            getattr(config, "policy_mode", "shared"),
            config.num_landlords, config.num_tenants, config.num_steps,
            config.initial_rent, config.marginal_cost, config.moving_cost,
            config.lease_term_months, config.excess_supply_ratio,
            config.price_sensitivity, config.incumbency_bonus,
            config.outside_option_quality, config.outside_option_cost,
            config.soft_affordability_threshold, config.burden_steepness,
            config.brand_pref_weight, config.quality_baseline,
            getattr(config, 'city', ''), config.seed,
        ],
    )


def insert_summary_stats(
    conn: duckdb.DuckDBPyConnection,
    run_id: int,
    stats_dict: dict,
) -> None:
    """Insert summary stats for a run."""
    conn.execute(
        """
        INSERT INTO summary_stats (
            run_id, mean_markup, hhi, avg_price_correlation,
            homeless_count, homeless_rate, mean_rent_burden,
            pct_cost_burdened, convergence_step, total_moves
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            run_id,
            stats_dict.get("mean_markup"),  # REVIEW(zen): dict.get() silently returns None for missing keys — use stats_dict["key"] to fail fast on bad data.
            stats_dict.get("final_hhi"),
            stats_dict.get("avg_price_correlation"),
            stats_dict.get("homeless_count"),
            stats_dict.get("homeless_rate"),
            stats_dict.get("mean_rent_burden"),
            stats_dict.get("pct_cost_burdened_30"),
            stats_dict.get("convergence_step"),
            stats_dict.get("total_moves"),
        ],
    )
