#!/usr/bin/env python3
"""
Diagnostic report from experiment_panel data.

Reads paired Control vs Treatment results and produces a text summary
answering: "Is MLP PPO learning useful Hub coordination at this N?"

Diagnostic signals:
  - Compliance rate trend
  - Hub reward trajectory
  - Action distribution diversity (entropy)
  - Price premium over control
  - Lerner Index comparison
  - Go/No-Go signal

Usage:
  uv run python scripts/diagnostic_report.py
  uv run python scripts/diagnostic_report.py --experiment-id diag_ll_5
  uv run python scripts/diagnostic_report.py --db-path data/marl.duckdb
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.analysis.metrics import (
    compute_compliance_rate,
    compute_lerner_index,
    compute_price_premium,
)
from src.db import get_db, init_schema


def _load_panel(
    db_path: Optional[Path] = None,
    experiment_id: Optional[str] = None,
) -> pd.DataFrame:
    """Load experiment_panel data from DuckDB into a DataFrame."""
    conn = get_db(db_path)
    init_schema(conn)

    query = "SELECT * FROM experiment_panel"
    params: list[str] = []
    if experiment_id:
        query += " WHERE experiment_id = ?"
        params.append(experiment_id)

    df = conn.execute(query, params).fetchdf()
    conn.close()
    return df


def _action_distribution_entropy(actions: pd.Series) -> float:
    """
    Shannon entropy of action distribution.

    Higher entropy = more diverse actions. Collapsed (single action) = 0.
    Max entropy for 5 actions = log2(5) ~= 2.32.
    """
    counts = actions.value_counts(normalize=True)
    # Filter out zero-probability entries to avoid log(0)
    probs = counts[counts > 0].values
    return float(-np.sum(probs * np.log2(probs)))


def _compliance_trend(panel_df: pd.DataFrame) -> tuple[float, float]:
    """
    Compute compliance rate in first half vs second half of episode.

    Returns (first_half_rate, second_half_rate).
    """
    treatment = panel_df[panel_df["condition"] == "treatment"]
    complied = treatment[["timestep", "complied"]].dropna(subset=["complied"])
    if complied.empty:
        return (float("nan"), float("nan"))

    mid = complied["timestep"].median()
    first_half = complied[complied["timestep"] <= mid]["complied"].mean()
    second_half = complied[complied["timestep"] > mid]["complied"].mean()
    return (float(first_half), float(second_half))


def _hub_reward_trend(panel_df: pd.DataFrame) -> tuple[float, float]:
    """
    Mean hub reward in first half vs second half (treatment only).

    Returns (first_half_mean, second_half_mean).
    """
    treatment = panel_df[panel_df["condition"] == "treatment"]
    hub_data = treatment[["timestep", "hub_reward"]].dropna(subset=["hub_reward"])
    if hub_data.empty:
        return (float("nan"), float("nan"))

    mid = hub_data["timestep"].median()
    first_half = hub_data[hub_data["timestep"] <= mid]["hub_reward"].mean()
    second_half = hub_data[hub_data["timestep"] > mid]["hub_reward"].mean()
    return (float(first_half), float(second_half))


def generate_report(
    panel_df: pd.DataFrame,
    marginal_cost: float = 350.0,
) -> str:
    """
    Generate a diagnostic text report from experiment panel data.

    Args:
        panel_df: DataFrame from experiment_panel table.
        marginal_cost: Per-unit marginal cost for Lerner Index.

    Returns:
        Multi-line string report.
    """
    lines: list[str] = []

    if panel_df.empty:
        return "No data found in experiment_panel. Run run_experiment.py first."

    # Report per unique num_landlords value
    for n_ll in sorted(panel_df["num_landlords"].unique()):
        subset = panel_df[panel_df["num_landlords"] == n_ll]
        n_episodes = subset["episode_id"].nunique()
        n_steps = subset["timestep"].nunique()

        lines.append("=" * 60)
        lines.append(f"DIAGNOSTIC: N = {n_ll} landlords")
        lines.append(f"  Episodes: {n_episodes}, Steps/episode: {n_steps}")
        lines.append("=" * 60)

        # --- Mean price ---
        control = subset[subset["condition"] == "control"]
        treatment = subset[subset["condition"] == "treatment"]
        ctrl_mean_price = control["price"].mean() if not control.empty else float("nan")
        treat_mean_price = treatment["price"].mean() if not treatment.empty else float("nan")

        lines.append(f"\n  Mean Price:")
        lines.append(f"    Control:   ${ctrl_mean_price:,.2f}")
        lines.append(f"    Treatment: ${treat_mean_price:,.2f}")

        # --- Price premium ---
        premium = compute_price_premium(subset)
        lines.append(f"    Premium:   {premium:+.2%}")

        # --- Lerner Index ---
        if not control.empty:
            ctrl_lerner = compute_lerner_index(control["price"], marginal_cost).mean()
        else:
            ctrl_lerner = float("nan")
        if not treatment.empty:
            treat_lerner = compute_lerner_index(treatment["price"], marginal_cost).mean()
        else:
            treat_lerner = float("nan")

        lines.append(f"\n  Lerner Index (mean):")
        lines.append(f"    Control:   {ctrl_lerner:.3f}")
        lines.append(f"    Treatment: {treat_lerner:.3f}")

        # --- Compliance rate ---
        compliance = compute_compliance_rate(subset)
        comp_first, comp_second = _compliance_trend(subset)
        lines.append(f"\n  Compliance Rate (Treatment):")
        lines.append(f"    Overall:    {compliance:.3f}")
        lines.append(f"    First half: {comp_first:.3f}")
        lines.append(f"    Second half:{comp_second:.3f}")
        comp_increasing = comp_second > comp_first

        # --- Hub action distribution ---
        if not treatment.empty:
            hub_actions = treatment["hub_recommendation_action"].dropna()
            if not hub_actions.empty:
                entropy = _action_distribution_entropy(hub_actions)
                action_counts = hub_actions.value_counts().sort_index()
                lines.append(f"\n  Hub Action Distribution (entropy={entropy:.2f}):")
                for act_val in range(5):
                    count = action_counts.get(act_val, 0)
                    pct = count / len(hub_actions) * 100 if len(hub_actions) > 0 else 0
                    lines.append(f"    Action {act_val}: {count:>6} ({pct:5.1f}%)")
            else:
                entropy = 0.0
                lines.append("\n  Hub Action Distribution: no data")
        else:
            entropy = 0.0
            lines.append("\n  Hub Action Distribution: no treatment data")

        # --- Hub reward trend ---
        hub_first, hub_second = _hub_reward_trend(subset)
        lines.append(f"\n  Hub Reward (Treatment):")
        lines.append(f"    Mean:       {treatment['hub_reward'].mean():.4f}" if not treatment.empty else "    Mean:       N/A")
        lines.append(f"    First half: {hub_first:.4f}")
        lines.append(f"    Second half:{hub_second:.4f}")

        # --- Go / No-Go signal ---
        lines.append(f"\n  {'─' * 40}")
        lines.append(f"  GO / NO-GO SIGNAL:")

        checks: list[tuple[str, bool]] = []

        # Check 1: Compliance > 0.3 and increasing
        comp_ok = compliance > 0.3 and comp_increasing
        checks.append((
            f"Compliance > 0.3 & increasing: {compliance:.3f}, trend={'UP' if comp_increasing else 'DOWN'}",
            comp_ok,
        ))

        # Check 2: Action entropy > 1.0 (not collapsed)
        ent_ok = entropy > 1.0
        checks.append((
            f"Action entropy > 1.0: {entropy:.2f}",
            ent_ok,
        ))

        # Check 3: Price premium positive
        prem_ok = premium > 0 and not np.isnan(premium)
        checks.append((
            f"Price premium > 0: {premium:+.2%}",
            prem_ok,
        ))

        all_pass = all(ok for _, ok in checks)
        for desc, ok in checks:
            status = "PASS" if ok else "FAIL"
            lines.append(f"    [{status}] {desc}")

        verdict = "GO" if all_pass else "NO-GO"
        lines.append(f"\n  Verdict: ** {verdict} ** for N={n_ll}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate diagnostic report from experiment panel data"
    )
    parser.add_argument(
        "--experiment-id", type=str, default=None,
        help="Filter to a specific experiment ID (default: all)",
    )
    parser.add_argument(
        "--db-path", type=Path, default=None,
        help="DuckDB file path (default: data/marl.duckdb)",
    )
    parser.add_argument(
        "--marginal-cost", type=float, default=350.0,
        help="Marginal cost per unit for Lerner Index (default: 350)",
    )

    args = parser.parse_args()

    print("Loading experiment panel data...")
    panel_df = _load_panel(
        db_path=args.db_path,
        experiment_id=args.experiment_id,
    )
    print(f"  Loaded {len(panel_df)} rows.\n")

    report = generate_report(panel_df, marginal_cost=args.marginal_cost)
    print(report)


if __name__ == "__main__":
    main()
