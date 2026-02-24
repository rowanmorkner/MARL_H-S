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
_DEFAULT_DB_PATH = _PROJECT_ROOT / "data" / "marl.duckdb"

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
    quality_baseline       REAL,
    seed          INTEGER,
    ingested_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(run_name, run_number)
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
    """Create all tables if they don't exist."""
    for statement in _SCHEMA_SQL.strip().split(";"):
        statement = statement.strip()
        if statement:
            conn.execute(statement)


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
    """Insert a new run record and return its run_id."""
    params = config_to_dict(config)

    # Get next run_id
    # REVIEW(bug): TOCTOU race — two concurrent inserts can read the same MAX(run_id) and collide.
    # Use AUTOINCREMENT / SEQUENCE, or INSERT ... RETURNING, or a write lock.
    result = conn.execute("SELECT COALESCE(MAX(run_id), 0) + 1 FROM runs").fetchone()
    run_id = result[0]

    conn.execute(
        """
        INSERT INTO runs (
            run_id, run_name, run_number, agent_type, episodes,
            num_landlords, num_tenants, num_steps, initial_rent, avg_income,
            marginal_cost, moving_cost, affordability_ratio, logit_temperature,
            lease_term, excess_supply, price_sensitivity, outside_option_quality,
            outside_option_cost, incumbency_bonus, soft_affordability_threshold,
            burden_steepness, brand_pref_weight, quality_baseline, seed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
    # REVIEW(perf): executemany is row-by-row insertion — orders of magnitude slower than
    # DuckDB bulk insert. Use conn.execute("INSERT INTO ... SELECT * FROM df") with a
    # pandas DataFrame or pyarrow Table for 10-100x speedup on large datasets.
    full_rows = [(run_id, *row) for row in rows]
    conn.executemany(
        """
        INSERT INTO market_history (
            run_id, timestep, landlord_id, price, occupancy,
            revenue, moves, vacancies, market_vacancy_rate
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        full_rows,
    )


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
    full_rows = [(run_id, *row) for row in rows]
    conn.executemany(
        """
        INSERT INTO tenant_history (
            run_id, timestep, tenant_id, income, current_rent,
            landlord_id, lease_timer, brand_pref, commute_cost
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        full_rows,
    )


def insert_summary_stats(
    conn: duckdb.DuckDBPyConnection,
    run_id: int,
    stats_dict: dict,
) -> None:
    """Insert summary stats for a run."""
    required_keys = [
        "mean_markup",
        "final_hhi",
        "avg_price_correlation",
        "homeless_count",
        "homeless_rate",
        "mean_rent_burden",
        "pct_cost_burdened_30",
        "convergence_step",
        "total_moves",
    ]
    missing = [k for k in required_keys if k not in stats_dict]
    if missing:
        raise KeyError(f"insert_summary_stats: missing required keys: {missing}")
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
            stats_dict["mean_markup"],
            stats_dict["final_hhi"],
            stats_dict["avg_price_correlation"],
            stats_dict["homeless_count"],
            stats_dict["homeless_rate"],
            stats_dict["mean_rent_burden"],
            stats_dict["pct_cost_burdened_30"],
            stats_dict["convergence_step"],
            stats_dict["total_moves"],
        ],
    )
