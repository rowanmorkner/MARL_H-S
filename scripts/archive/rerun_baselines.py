#!/usr/bin/env python3
"""
Re-run OccupancyRuleAgent baselines for all experiments in a sweep DB.

Deletes old baseline rows from experiment_panel and experiment_tenant_snapshot,
then re-runs baseline episodes with matched seeds using the updated agent logic.

Usage:
    uv run python scripts/rerun_baselines.py
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import duckdb
from src.config import SimulationConfig, configs_from_dict
from src.evaluation import _run_episode
from src.db import init_schema, insert_panel_rows, insert_tenant_snapshot_rows

DB_PATH = _PROJECT_ROOT / "results" / "sweep_20260401_191522" / "sweep.duckdb"


def main():
    conn = duckdb.connect(str(DB_PATH))
    init_schema(conn)

    # Get all distinct experiments and their configs
    experiments = conn.execute("""
        SELECT DISTINCT experiment_id, num_landlords, num_tenants, num_steps,
               initial_rent, marginal_cost, moving_cost, lease_term_months,
               excess_supply_ratio, price_sensitivity, incumbency_bonus,
               outside_option_quality, outside_option_cost,
               soft_affordability_threshold, burden_steepness,
               brand_pref_weight, quality_baseline, city, seed
        FROM run_configs
        ORDER BY experiment_id
    """).fetchall()

    col_names = [desc[0] for desc in conn.description]
    print(f"Found {len(experiments)} experiments to re-run baselines for")

    # Delete old baseline data
    print("Deleting old baseline rows from experiment_panel...")
    deleted_panel = conn.execute(
        "DELETE FROM experiment_panel WHERE condition = 'baseline'"
    ).fetchone()[0]
    print(f"  Deleted {deleted_panel} panel rows")

    print("Deleting old baseline rows from experiment_tenant_snapshot...")
    deleted_tenant = conn.execute(
        "DELETE FROM experiment_tenant_snapshot WHERE condition = 'baseline'"
    ).fetchone()[0]
    print(f"  Deleted {deleted_tenant} tenant snapshot rows")

    # Re-run baselines
    for idx, row in enumerate(experiments):
        exp = dict(zip(col_names, row))
        experiment_id = exp["experiment_id"]
        seed = exp["seed"]

        # Build SimulationConfig from the stored parameters
        config = SimulationConfig(
            num_landlords=exp["num_landlords"],
            num_tenants=exp["num_tenants"],
            num_steps=exp["num_steps"],
            initial_rent=exp["initial_rent"],
            marginal_cost=exp["marginal_cost"],
            moving_cost=exp["moving_cost"],
            lease_term_months=exp["lease_term_months"],
            excess_supply_ratio=exp["excess_supply_ratio"],
            price_sensitivity=exp["price_sensitivity"],
            incumbency_bonus=exp["incumbency_bonus"],
            outside_option_quality=exp["outside_option_quality"],
            outside_option_cost=exp["outside_option_cost"],
            soft_affordability_threshold=exp["soft_affordability_threshold"],
            burden_steepness=exp["burden_steepness"],
            brand_pref_weight=exp["brand_pref_weight"],
            quality_baseline=exp["quality_baseline"],
            city=exp["city"] or "",
            seed=seed,
        )

        N = config.num_landlords
        print(f"\n[{idx+1}/{len(experiments)}] {experiment_id} (N={N}, seed={seed})")

        # Run baseline episode with matched seed
        baseline_rows, baseline_tenant_rows = _run_episode(
            config, "rule_baseline", seed=seed,
        )

        # Format rows for insertion
        all_rows = []
        for row_data in baseline_rows:
            all_rows.append((
                experiment_id, 0, *row_data[:2],
                "baseline",
                *row_data[2:],
                N, seed,
            ))

        all_tenant_rows = []
        for row_data in baseline_tenant_rows:
            all_tenant_rows.append((experiment_id, 0, "baseline", *row_data))

        insert_panel_rows(conn, all_rows)
        insert_tenant_snapshot_rows(conn, all_tenant_rows)
        print(f"  Inserted {len(all_rows)} panel + {len(all_tenant_rows)} tenant rows")

    conn.close()
    print("\nDone! All baselines re-run with updated OccupancyRuleAgent.")


if __name__ == "__main__":
    main()
