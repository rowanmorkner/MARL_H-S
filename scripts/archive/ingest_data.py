#!/usr/bin/env python3
"""
One-time migration: ingest existing CSV data directories into DuckDB.

Walks all data/<sweep_name>/run_N/ directories, parses sweep params from
directory names, and uses DuckDB's native CSV reader for fast bulk loading.

Idempotent: skips runs already present in the DB (matched by run_name + run_number).

Usage:
    uv run python scripts/ingest_data.py
    uv run python scripts/ingest_data.py --db-path data/marl.duckdb  # explicit path
"""

import argparse
import re
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"

from src.config import SimulationConfig
from src.db import get_db, init_schema, create_run, insert_summary_stats
from src.analysis.metrics import summary_stats


def _parse_sweep_params(dir_name: str) -> dict:
    """Parse sweep parameters from directory name like 'sweep_ep_1000_ll_5_rent_2000'."""
    params = {}

    ep_match = re.search(r"ep_(\d+)", dir_name)
    if ep_match:
        params["episodes"] = int(ep_match.group(1))

    ll_match = re.search(r"ll_(\d+)", dir_name)
    if ll_match:
        params["num_landlords"] = int(ll_match.group(1))

    rent_match = re.search(r"rent_(\d+)", dir_name)
    if rent_match:
        params["initial_rent"] = float(rent_match.group(1))

    return params


def _build_config_from_sweep(sweep_params: dict) -> SimulationConfig:
    """Build a SimulationConfig with sweep overrides applied."""
    config = SimulationConfig()
    if "num_landlords" in sweep_params:
        config.num_landlords = sweep_params["num_landlords"]
    if "initial_rent" in sweep_params:
        config.initial_rent = sweep_params["initial_rent"]
    return config


def main():
    parser = argparse.ArgumentParser(description="Ingest existing CSV data into DuckDB")
    parser.add_argument(
        "--db-path", type=Path, default=None,
        help="Path to DuckDB file (default: data/marl.duckdb)",
    )
    args = parser.parse_args()

    conn = get_db(args.db_path)
    init_schema(conn)

    # Find existing runs already in DB
    existing = set()
    for row in conn.execute("SELECT run_name, run_number FROM runs").fetchall():
        existing.add((row[0], row[1]))

    # Walk data directories
    if not _DATA_DIR.exists():
        print("No data/ directory found. Nothing to ingest.")
        return

    sweep_dirs = sorted([d for d in _DATA_DIR.iterdir() if d.is_dir()])
    total_ingested = 0
    total_skipped = 0
    start = time.time()

    for sweep_dir in sweep_dirs:
        run_name = sweep_dir.name

        run_dirs = sorted(sweep_dir.glob("run_*"))
        if not run_dirs:
            continue

        sweep_params = _parse_sweep_params(run_name)
        config = _build_config_from_sweep(sweep_params)
        episodes = sweep_params.get("episodes")

        for run_dir in run_dirs:
            run_match = re.fullmatch(r"run_(\d+)", run_dir.name)
            if not run_match:
                continue
            run_number = int(run_match.group(1))

            if (run_name, run_number) in existing:
                total_skipped += 1
                continue

            market_csv = run_dir / "market_history.csv"
            tenant_csv = run_dir / "tenant_history.csv"

            if not market_csv.exists() or not tenant_csv.exists():
                print(f"  SKIP {run_name}/run_{run_number} (missing CSVs)")
                continue

            print(f"  Ingesting {run_name}/run_{run_number}...", end=" ", flush=True)

            agent_type = "RLAgent"
            run_id = create_run(conn, run_name, run_number, config, agent_type, episodes=episodes)

            # Use DuckDB native CSV reader for bulk loading (no pandas, no Python loops)
            conn.execute(
                f"""
                INSERT INTO market_history
                SELECT {run_id} as run_id, timestep, landlord_id::SMALLINT, price,
                       occupancy, revenue, moves::INTEGER, vacancies::INTEGER, market_vacancy_rate
                FROM read_csv_auto('{market_csv}')
                """
            )

            conn.execute(
                f"""
                INSERT INTO tenant_history
                SELECT {run_id} as run_id, timestep::INTEGER, tenant_id::INTEGER,
                       income, current_rent, landlord_id::SMALLINT,
                       lease_timer::SMALLINT, brand_pref, commute_cost
                FROM read_csv_auto('{tenant_csv}')
                """
            )

            # Compute summary stats from DB (no pandas needed)
            market_df = conn.execute(
                "SELECT * FROM market_history WHERE run_id = ?", [run_id]
            ).df()
            tenant_df = conn.execute(
                "SELECT * FROM tenant_history WHERE run_id = ?", [run_id]
            ).df()
            stats = summary_stats(
                tenant_df, market_df,
                marginal_cost=config.marginal_cost,
                affordability_ratio=config.affordability_ratio,
            )
            insert_summary_stats(conn, run_id, stats)

            n_market = len(market_df)
            n_tenant = len(tenant_df)

            total_ingested += 1
            print(f"run_id={run_id} ({n_market} market, {n_tenant} tenant rows)")

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s. Ingested: {total_ingested}, Skipped: {total_skipped}")

    count = conn.execute("SELECT count(*) FROM runs").fetchone()[0]
    print(f"Total runs in DB: {count}")

    conn.close()


if __name__ == "__main__":
    main()
