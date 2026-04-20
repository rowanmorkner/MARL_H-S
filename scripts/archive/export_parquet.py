#!/usr/bin/env python3
"""
Export analysis dataframes from sweep DuckDB to parquet files.

Creates self-contained parquet files so the analysis Rmds don't need
the full DuckDB (which is too large to submit).

Usage:
    uv run python scripts/export_parquet.py
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import duckdb

DB_PATH = _PROJECT_ROOT / "results" / "sweep_20260401_191522" / "sweep.duckdb"
OUT_DIR = _PROJECT_ROOT / "reports" / "analysis" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # 1. Steady-state panel for IPPO only (with configs) - used by regressions
    print("Exporting ippo_panel.parquet...")
    con.execute(f"""
        COPY (
            SELECT p.experiment_id, p.timestep, p.landlord_id,
                   p.price, p.occupancy, p.profit, p.vacancy_rate,
                   p.num_landlords, p.market_mean_price,
                   c.marginal_cost, c.moving_cost, c.lease_term_months,
                   c.excess_supply_ratio, c.price_sensitivity,
                   c.seed AS train_seed
            FROM experiment_panel p
            LEFT JOIN run_configs c ON p.experiment_id = c.experiment_id
            WHERE p.condition = 'control'
              AND p.timestep >= 120
              AND p.price > 0
        ) TO '{OUT_DIR}/ippo_panel.parquet' (FORMAT PARQUET)
    """)

    # 2. Steady-state panel for both conditions (with configs) - used by pooled regression
    print("Exporting both_panel.parquet...")
    con.execute(f"""
        COPY (
            SELECT p.experiment_id, p.timestep, p.landlord_id,
                   p.condition, p.price, p.occupancy, p.profit,
                   p.vacancy_rate, p.num_landlords, p.market_mean_price,
                   c.marginal_cost, c.moving_cost, c.lease_term_months,
                   c.excess_supply_ratio, c.price_sensitivity,
                   c.seed AS train_seed
            FROM experiment_panel p
            LEFT JOIN run_configs c ON p.experiment_id = c.experiment_id
            WHERE p.timestep >= 120
              AND p.price > 0
        ) TO '{OUT_DIR}/both_panel.parquet' (FORMAT PARQUET)
    """)

    # 3. Convergence time series (all timesteps, control only) - used by fig03
    print("Exporting convergence.parquet...")
    con.execute(f"""
        COPY (
            SELECT num_landlords, timestep,
                   AVG(market_mean_price) AS mean_mkt_price,
                   STDDEV(market_mean_price) / SQRT(COUNT(*)) AS se
            FROM experiment_panel
            WHERE condition = 'control'
            GROUP BY num_landlords, timestep
            ORDER BY num_landlords, timestep
        ) TO '{OUT_DIR}/convergence.parquet' (FORMAT PARQUET)
    """)

    # 4. Price density sample (2% sample, both conditions, steady state) - used by fig02
    print("Exporting price_sample.parquet...")
    con.execute(f"""
        COPY (
            SELECT num_landlords, condition, price
            FROM experiment_panel
            WHERE timestep >= 120
            USING SAMPLE 2 PERCENT (bernoulli)
        ) TO '{OUT_DIR}/price_sample.parquet' (FORMAT PARQUET)
    """)

    con.close()

    # Report sizes
    for f in sorted(OUT_DIR.glob("*.parquet")):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name}: {size_mb:.1f} MB")

    print("\nDone!")


if __name__ == "__main__":
    main()
