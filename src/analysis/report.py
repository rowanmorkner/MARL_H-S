"""
Report orchestrator: generates plots and summary stats from simulation data.

Supports two modes:
  1. generate_report_from_db() — queries DuckDB (primary path)
  2. generate_report()         — reads CSVs (legacy, used by ingest_data.py)

Usage:
    from src.analysis.report import generate_report_from_db
    generate_report_from_db(conn, run_id, output_dir, config)
"""

from pathlib import Path
from typing import Optional, cast

import duckdb
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from . import metrics
from . import plots
from ..config import SimulationConfig


# Explicit dtypes for fast CSV loading (halves memory vs float64 defaults)
TENANT_DTYPES = {
    "timestep": "int32",
    "tenant_id": "int32",
    "income": "float32",
    "current_rent": "float32",
    "landlord_id": "int16",
    "lease_timer": "int16",
    "brand_pref": "float32",
    "commute_cost": "float32",
}

MARKET_DTYPES = {
    "timestep": "int32",
    "landlord_id": "int16",
    "price": "float32",
    "occupancy": "float32",
    "revenue": "float32",
    "moves": "int32",
    "vacancies": "int32",
    "market_vacancy_rate": "float32",
}


def generate_report(
    tenant_csv: Path,
    market_csv: Path,
    output_dir: Path,
    plots_dir: Optional[Path] = None,
    config: Optional[SimulationConfig] = None,
) -> Path:
    """
    Generate all analysis plots and summary stats from simulation output.

    Args:
        tenant_csv: Path to tenant history CSV.
        market_csv: Path to market history CSV.
        output_dir: Directory to save summary_stats.txt.
        plots_dir: Directory to save PNGs. Defaults to output_dir if not provided.
        config: Optional SimulationConfig for economic parameters.
                Falls back to SimulationConfig defaults if not provided.

    Returns:
        Path to the output directory.
    """
    # Use defaults if no config provided
    if config is None:
        config = SimulationConfig()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plots go into a separate subdirectory if specified
    plots_dir = Path(plots_dir) if plots_dir else output_dir
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Load data with explicit dtypes
    # cast() needed because pandas DtypeArg stub doesn't accept dict[str, str]
    tenant_df = pd.read_csv(tenant_csv, dtype=cast(dict, TENANT_DTYPES))
    market_df = pd.read_csv(market_csv, dtype=cast(dict, MARKET_DTYPES))

    # Economic parameters from config
    marginal_cost = config.marginal_cost
    initial_rent = config.initial_rent
    affordability_ratio = config.affordability_ratio
    target_occupancy = config.target_occupancy

    # REVIEW(memory): All 13 figures are created eagerly before any are saved/closed.
    # At ~5-20MB per figure, this holds ~65-260MB in memory simultaneously.
    # Generate-save-close one at a time, or use a generator pattern.
    # --- Generate all plots ---
    # Each entry: (filename, figure_function_call)
    plot_specs = [
        ("01_price_trajectories", plots.plot_price_trajectories(market_df, marginal_cost)),
        ("02_occupancy_trajectories", plots.plot_occupancy_trajectories(market_df, target_occupancy)),
        ("03_homeless_over_time", plots.plot_homeless_over_time(tenant_df)),
        ("04_income_distribution", plots.plot_income_distribution(tenant_df, initial_rent, affordability_ratio)),
        ("05_price_convergence", plots.plot_price_convergence(market_df)),
        ("06_price_correlation_heatmap", plots.plot_price_correlation_heatmap(market_df)),
        ("07_revenue_over_time", plots.plot_revenue_over_time(market_df)),
        ("08_markup_over_time", plots.plot_markup_over_time(market_df, marginal_cost)),
        ("09_hhi_over_time", plots.plot_hhi_over_time(market_df)),
        ("10_rent_burden_distribution", plots.plot_rent_burden_distribution(tenant_df)),
        ("11_rent_burden_over_time", plots.plot_rent_burden_over_time(tenant_df)),
        ("12_tenant_mobility", plots.plot_tenant_mobility(market_df)),
        ("13_consumer_surplus", plots.plot_consumer_surplus(tenant_df, affordability_ratio)),
    ]

    for filename, fig in plot_specs:
        fig.savefig(plots_dir / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # --- Summary stats ---
    stats = metrics.summary_stats(tenant_df, market_df, marginal_cost, affordability_ratio)
    _write_summary(stats, output_dir / "summary_stats.txt")

    return output_dir


def _write_summary(stats: dict, path: Path) -> None:
    """Write human-readable summary statistics to a text file."""
    lines = [
        "=" * 50,
        "SIMULATION SUMMARY STATISTICS",
        "=" * 50,
        "",
        f"Simulation length: {stats['final_step']} timesteps",
        "",
        "--- Final Prices ---",
    ]

    for lid, price in sorted(stats["final_prices"].items()):
        lines.append(f"  Landlord {lid}: ${price:,.2f}/mo")

    lines += [
        "",
        f"Mean markup (price/marginal cost): {stats['mean_markup']:.3f}x",
        f"HHI (market concentration):        {stats['final_hhi']:.1f}",
        f"Avg pairwise price correlation:    {stats['avg_price_correlation']:.3f}",
        "",
        "--- Tenant Welfare ---",
        f"Homeless count:        {stats['homeless_count']}",
        f"Homeless rate:         {stats['homeless_rate']:.2%}",
        f"Mean rent burden:      {stats['mean_rent_burden']:.1%}",
        f"% cost-burdened (>30%): {stats['pct_cost_burdened_30']:.1%}",
        "",
        "--- Dynamics ---",
        f"Price convergence at timestep: {stats['convergence_step'] if stats['convergence_step'] >= 0 else 'Never'}",
        f"Total tenant moves:            {stats['total_moves']}",
        "",
        "=" * 50,
    ]

    path.write_text("\n".join(lines) + "\n")


def generate_report_from_db(
    conn: duckdb.DuckDBPyConnection,
    run_id: int,
    output_dir: Path,
    config: Optional[SimulationConfig] = None,
) -> Path:
    """
    Generate plots and summary stats by querying DuckDB.

    Produces 3 plots (price trajectories, occupancy, tenant mobility)
    plus summary_stats.txt.

    Args:
        conn: Open DuckDB connection.
        run_id: The run_id to query.
        output_dir: Directory to save summary_stats.txt and plots/.
        config: SimulationConfig for economic parameters.

    Returns:
        Path to the output directory.
    """
    if config is None:
        config = SimulationConfig()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    marginal_cost = config.marginal_cost
    target_occupancy = config.target_occupancy
    affordability_ratio = config.affordability_ratio

    # Query data from DuckDB into DataFrames
    # REVIEW(zen): No validation that query returns rows — empty results silently produce
    # broken plots and NaN stats. Add: if market_df.empty: raise ValueError(...)
    market_df = conn.execute(
        "SELECT timestep, landlord_id, price, occupancy, revenue, moves, vacancies, market_vacancy_rate "
        "FROM market_history WHERE run_id = ? ORDER BY timestep, landlord_id",
        [run_id],
    ).df()

    tenant_df = conn.execute(
        "SELECT timestep, tenant_id, income, current_rent, landlord_id, lease_timer, brand_pref, commute_cost "
        "FROM tenant_history WHERE run_id = ? ORDER BY timestep, tenant_id",
        [run_id],
    ).df()

    # Generate 3 plots
    plot_specs = [
        ("01_price_trajectories", plots.plot_price_trajectories(market_df, marginal_cost)),
        ("02_occupancy_trajectories", plots.plot_occupancy_trajectories(market_df, target_occupancy)),
        ("12_tenant_mobility", plots.plot_tenant_mobility(market_df)),
    ]

    for filename, fig in plot_specs:
        fig.savefig(plots_dir / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Summary stats
    stats = metrics.summary_stats(tenant_df, market_df, marginal_cost, affordability_ratio)
    _write_summary(stats, output_dir / "summary_stats.txt")

    # Also insert into DB (idempotently for a given run_id)
    from ..db import insert_summary_stats
    # Ensure re-running report generation for the same run_id does not fail due to
    # primary key conflicts on summary_stats.run_id.
    conn.execute("DELETE FROM summary_stats WHERE run_id = ?", [run_id])
    insert_summary_stats(conn, run_id, stats)

    return output_dir
