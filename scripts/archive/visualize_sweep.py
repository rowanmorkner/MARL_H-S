#!/usr/bin/env python3
"""
Visualize diagnostic sweep results: training logs + DuckDB evaluation data.

Produces a 3x3 multi-panel figure saved to data/sweep_diagnostics.png.

Row 1 — Training dynamics (from models/sweep_ll_{N}_treatment/training_log.json):
  Panel 1: Compliance rate over training epochs, one line per N
  Panel 2: Mean hub reward over training epochs, one line per N
  Panel 3: Mean price over training epochs, one line per N

Row 2 — Evaluation results (from DuckDB experiment_panel):
  Panel 4: Bar chart — mean price by N, Control vs Treatment
  Panel 5: Bar chart — mean occupancy by N, Control vs Treatment
  Panel 6: Line plot — compliance rate over evaluation timesteps, per N

Row 3 — Per-N detail (from DuckDB):
  Panel 7: Price trajectories over timesteps for N=10, Control vs Treatment
  Panel 8: Hub action distribution (stacked bar) by N
  Panel 9: Revenue comparison — total revenue by N, Control vs Treatment

Usage:
  uv run python scripts/visualize_sweep.py
  uv run python scripts/visualize_sweep.py --db-path data/marl.duckdb
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import duckdb

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"
_OUTPUT_PATH = _PROJECT_ROOT / "data" / "sweep_diagnostics.png"

# Color palette for N values (colorblind-friendly)
_COLORS = {
    2: "#E69F00",
    5: "#56B4E9",
    10: "#009E73",
    15: "#F0E442",
    20: "#CC79A7",
}

_CONTROL_COLOR = "#4477AA"
_TREATMENT_COLOR = "#EE6677"


def _load_training_logs(models_dir: Path) -> dict[int, list[dict]]:
    """Load training_log.json for each available N.

    Returns {N: [epoch_dict, ...]} for each sweep_ll_{N}_treatment dir found.
    """
    logs: dict[int, list[dict]] = {}
    for log_path in sorted(models_dir.glob("sweep_ll_*_treatment/training_log.json")):
        # Extract N from directory name: sweep_ll_{N}_treatment
        dir_name = log_path.parent.name
        parts = dir_name.split("_")
        # parts = ["sweep", "ll", "{N}", "treatment"]
        try:
            n = int(parts[2])
        except (IndexError, ValueError):
            continue
        with open(log_path) as f:
            logs[n] = json.load(f)
    return logs


def _get_color(n: int) -> str:
    """Get a color for a given N value."""
    return _COLORS.get(n, "#999999")


def _load_eval_data(db_path: Path) -> "duckdb.DuckDBPyConnection":
    """Open DuckDB connection (read-only)."""
    return duckdb.connect(str(db_path), read_only=True)


def _detect_n_values(conn: "duckdb.DuckDBPyConnection") -> list[int]:
    """Auto-detect which N values have data in experiment_panel."""
    rows = conn.execute(
        "SELECT DISTINCT num_landlords FROM experiment_panel ORDER BY num_landlords"
    ).fetchall()
    return [int(r[0]) for r in rows if r[0] is not None]


# ---- Row 1: Training dynamics ----


def _plot_training_compliance(ax: plt.Axes, logs: dict[int, list[dict]]) -> None:
    """Panel 1: Compliance rate over training epochs."""
    for n in sorted(logs.keys()):
        epochs = [e.get("outer_epoch", i) for i, e in enumerate(logs[n])]
        rates = [e.get("compliance_rate", float("nan")) for e in logs[n]]
        ax.plot(epochs, rates, marker="o", markersize=3, label=f"N={n}",
                color=_get_color(n), linewidth=1.5)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Compliance rate")
    ax.set_title("Training: Compliance Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def _plot_training_hub_reward(ax: plt.Axes, logs: dict[int, list[dict]]) -> None:
    """Panel 2: Mean hub reward over training epochs."""
    for n in sorted(logs.keys()):
        epochs = [e.get("outer_epoch", i) for i, e in enumerate(logs[n])]
        rewards = [e.get("hub_mean_reward", float("nan")) for e in logs[n]]
        ax.plot(epochs, rewards, marker="o", markersize=3, label=f"N={n}",
                color=_get_color(n), linewidth=1.5)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Mean hub reward")
    ax.set_title("Training: Hub Reward")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def _plot_training_price(ax: plt.Axes, logs: dict[int, list[dict]]) -> None:
    """Panel 3: Mean price over training epochs."""
    for n in sorted(logs.keys()):
        epochs = [e.get("outer_epoch", i) for i, e in enumerate(logs[n])]
        prices = [e.get("mean_price", float("nan")) for e in logs[n]]
        ax.plot(epochs, prices, marker="o", markersize=3, label=f"N={n}",
                color=_get_color(n), linewidth=1.5)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Mean price ($)")
    ax.set_title("Training: Mean Price")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


# ---- Row 2: Evaluation results ----


def _plot_eval_price_bars(
    ax: plt.Axes,
    conn: "duckdb.DuckDBPyConnection",
    n_values: list[int],
) -> None:
    """Panel 4: Bar chart — mean price by N, Control vs Treatment."""
    ctrl_prices = []
    treat_prices = []
    for n in n_values:
        row = conn.execute(
            "SELECT AVG(price) FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'control'",
            [n],
        ).fetchone()
        ctrl_prices.append(row[0] if row and row[0] is not None else 0)

        row = conn.execute(
            "SELECT AVG(price) FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'treatment'",
            [n],
        ).fetchone()
        treat_prices.append(row[0] if row and row[0] is not None else 0)

    x = np.arange(len(n_values))
    width = 0.35
    ax.bar(x - width / 2, ctrl_prices, width, label="Control",
           color=_CONTROL_COLOR, alpha=0.85)
    ax.bar(x + width / 2, treat_prices, width, label="Treatment",
           color=_TREATMENT_COLOR, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in n_values])
    ax.set_xlabel("Number of landlords (N)")
    ax.set_ylabel("Mean price ($)")
    ax.set_title("Eval: Mean Price by N")
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)


def _plot_eval_occupancy_bars(
    ax: plt.Axes,
    conn: "duckdb.DuckDBPyConnection",
    n_values: list[int],
) -> None:
    """Panel 5: Bar chart — mean occupancy by N, Control vs Treatment."""
    ctrl_occ = []
    treat_occ = []
    for n in n_values:
        row = conn.execute(
            "SELECT AVG(occupancy) FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'control'",
            [n],
        ).fetchone()
        ctrl_occ.append(row[0] if row and row[0] is not None else 0)

        row = conn.execute(
            "SELECT AVG(occupancy) FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'treatment'",
            [n],
        ).fetchone()
        treat_occ.append(row[0] if row and row[0] is not None else 0)

    x = np.arange(len(n_values))
    width = 0.35
    ax.bar(x - width / 2, ctrl_occ, width, label="Control",
           color=_CONTROL_COLOR, alpha=0.85)
    ax.bar(x + width / 2, treat_occ, width, label="Treatment",
           color=_TREATMENT_COLOR, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in n_values])
    ax.set_xlabel("Number of landlords (N)")
    ax.set_ylabel("Mean occupancy")
    ax.set_title("Eval: Mean Occupancy by N")
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)


def _plot_eval_compliance_timeseries(
    ax: plt.Axes,
    conn: "duckdb.DuckDBPyConnection",
    n_values: list[int],
) -> None:
    """Panel 6: Compliance rate over evaluation timesteps, one line per N."""
    for n in n_values:
        rows = conn.execute(
            "SELECT timestep, AVG(CAST(complied AS DOUBLE)) AS comp_rate "
            "FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'treatment' AND complied IS NOT NULL "
            "GROUP BY timestep ORDER BY timestep",
            [n],
        ).fetchall()
        if not rows:
            continue
        timesteps = [r[0] for r in rows]
        rates = [r[1] for r in rows]
        ax.plot(timesteps, rates, marker=".", markersize=3, label=f"N={n}",
                color=_get_color(n), linewidth=1.5)
    ax.set_xlabel("Evaluation timestep")
    ax.set_ylabel("Compliance rate")
    ax.set_title("Eval: Compliance over Timesteps")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


# ---- Row 3: Per-N detail ----


def _plot_price_trajectory_n10(
    ax: plt.Axes,
    conn: "duckdb.DuckDBPyConnection",
    n_values: list[int],
) -> None:
    """Panel 7: Price trajectories over timesteps for N=10, Control vs Treatment.

    Falls back to the median N if N=10 is not available.
    """
    # Pick N=10 if available, else the middle N
    target_n = 10 if 10 in n_values else n_values[len(n_values) // 2]

    for cond, color, ls in [
        ("control", _CONTROL_COLOR, "-"),
        ("treatment", _TREATMENT_COLOR, "--"),
    ]:
        rows = conn.execute(
            "SELECT timestep, AVG(price) AS mean_price "
            "FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = ? "
            "GROUP BY timestep ORDER BY timestep",
            [target_n, cond],
        ).fetchall()
        if not rows:
            continue
        timesteps = [r[0] for r in rows]
        prices = [r[1] for r in rows]
        ax.plot(timesteps, prices, linestyle=ls, linewidth=1.5,
                color=color, label=cond.capitalize())

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Mean price ($)")
    ax.set_title(f"Price Trajectory (N={target_n})")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def _plot_hub_action_distribution(
    ax: plt.Axes,
    conn: "duckdb.DuckDBPyConnection",
    n_values: list[int],
) -> None:
    """Panel 8: Hub action distribution (stacked bar) by N.

    Shows fraction of actions 0-4 for each N value (treatment only).
    """
    action_labels = [0, 1, 2, 3, 4]
    action_colors = ["#332288", "#88CCEE", "#44AA99", "#DDCC77", "#CC6677"]

    fractions = {a: [] for a in action_labels}
    valid_n = []

    for n in n_values:
        rows = conn.execute(
            "SELECT hub_recommendation_action, COUNT(*) AS cnt "
            "FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'treatment' "
            "  AND hub_recommendation_action IS NOT NULL "
            "GROUP BY hub_recommendation_action "
            "ORDER BY hub_recommendation_action",
            [n],
        ).fetchall()
        if not rows:
            continue
        valid_n.append(n)
        total = sum(r[1] for r in rows)
        counts = {int(r[0]): r[1] for r in rows}
        for a in action_labels:
            fractions[a].append(counts.get(a, 0) / total if total > 0 else 0)

    if not valid_n:
        ax.text(0.5, 0.5, "No treatment data", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("Hub Action Distribution")
        return

    x = np.arange(len(valid_n))
    width = 0.6
    bottom = np.zeros(len(valid_n))
    for a_idx, a in enumerate(action_labels):
        vals = np.array(fractions[a])
        ax.bar(x, vals, width, bottom=bottom, label=f"Action {a}",
               color=action_colors[a_idx], alpha=0.85)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in valid_n])
    ax.set_xlabel("Number of landlords (N)")
    ax.set_ylabel("Fraction")
    ax.set_title("Hub Action Distribution")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)


def _plot_revenue_bars(
    ax: plt.Axes,
    conn: "duckdb.DuckDBPyConnection",
    n_values: list[int],
) -> None:
    """Panel 9: Total revenue by N, Control vs Treatment."""
    ctrl_rev = []
    treat_rev = []
    for n in n_values:
        row = conn.execute(
            "SELECT SUM(revenue) FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'control'",
            [n],
        ).fetchone()
        ctrl_rev.append(row[0] if row and row[0] is not None else 0)

        row = conn.execute(
            "SELECT SUM(revenue) FROM experiment_panel "
            "WHERE num_landlords = ? AND condition = 'treatment'",
            [n],
        ).fetchone()
        treat_rev.append(row[0] if row and row[0] is not None else 0)

    x = np.arange(len(n_values))
    width = 0.35
    ax.bar(x - width / 2, ctrl_rev, width, label="Control",
           color=_CONTROL_COLOR, alpha=0.85)
    ax.bar(x + width / 2, treat_rev, width, label="Treatment",
           color=_TREATMENT_COLOR, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in n_values])
    ax.set_xlabel("Number of landlords (N)")
    ax.set_ylabel("Total revenue ($)")
    ax.set_title("Eval: Total Revenue by N")
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    # Format y-axis with thousands separator
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize diagnostic sweep results (training + eval)"
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=_PROJECT_ROOT / "data" / "marl.duckdb",
        help="Path to DuckDB file (default: data/marl.duckdb)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_OUTPUT_PATH,
        help="Output PNG path (default: data/sweep_diagnostics.png)",
    )
    args = parser.parse_args()

    # ---- Load data sources ----
    print("Loading training logs...")
    logs = _load_training_logs(_MODELS_DIR)
    training_n = sorted(logs.keys())
    print(f"  Found training logs for N = {training_n}")

    print("Loading evaluation data from DuckDB...")
    conn = _load_eval_data(args.db_path)
    eval_n = _detect_n_values(conn)
    print(f"  Found evaluation data for N = {eval_n}")

    if not training_n and not eval_n:
        print("No data found. Run the sweep first.")
        conn.close()
        return

    # ---- Build figure ----
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    fig.suptitle("Diagnostic Sweep: Hub-and-Spoke Coordination", fontsize=14, y=0.98)

    # Row 1: Training dynamics
    if training_n:
        _plot_training_compliance(axes[0, 0], logs)
        _plot_training_hub_reward(axes[0, 1], logs)
        _plot_training_price(axes[0, 2], logs)
    else:
        for j in range(3):
            axes[0, j].text(0.5, 0.5, "No training logs found",
                            ha="center", va="center", transform=axes[0, j].transAxes)
            axes[0, j].set_title(["Training: Compliance Rate",
                                  "Training: Hub Reward",
                                  "Training: Mean Price"][j])

    # Row 2: Evaluation results
    if eval_n:
        _plot_eval_price_bars(axes[1, 0], conn, eval_n)
        _plot_eval_occupancy_bars(axes[1, 1], conn, eval_n)
        _plot_eval_compliance_timeseries(axes[1, 2], conn, eval_n)
    else:
        for j in range(3):
            axes[1, j].text(0.5, 0.5, "No evaluation data found",
                            ha="center", va="center", transform=axes[1, j].transAxes)
            axes[1, j].set_title(["Eval: Mean Price by N",
                                  "Eval: Mean Occupancy by N",
                                  "Eval: Compliance over Timesteps"][j])

    # Row 3: Per-N detail
    if eval_n:
        _plot_price_trajectory_n10(axes[2, 0], conn, eval_n)
        _plot_hub_action_distribution(axes[2, 1], conn, eval_n)
        _plot_revenue_bars(axes[2, 2], conn, eval_n)
    else:
        for j in range(3):
            axes[2, j].text(0.5, 0.5, "No evaluation data found",
                            ha="center", va="center", transform=axes[2, j].transAxes)
            axes[2, j].set_title(["Price Trajectory (N=10)",
                                  "Hub Action Distribution",
                                  "Eval: Total Revenue by N"][j])

    conn.close()

    # ---- Save ----
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.output), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nFigure saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
