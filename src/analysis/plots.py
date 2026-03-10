"""
Visualization functions for housing market simulation analysis.

Each function takes DataFrames (and optional config params), creates a single
matplotlib Figure, and returns it. The caller is responsible for saving/closing.

Organized into three tiers:
  A: Market Dynamics (basic time series)
  B: Collusion & Competition Detection (capstone thesis core)
  C: Welfare & Distributional Analysis

Plots adapt automatically: individual lines for <= 10 landlords,
aggregate (mean + min/max band) for larger markets.
"""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/thread use

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .metrics import (
    compute_hhi,
    compute_homeless_count,
    compute_markup,
    compute_price_correlation,
    compute_price_spread,
    compute_rent_burden,
    compute_rent_burden_over_time,
    compute_consumer_surplus,
)

# Consistent color palette for landlords (individual line mode)
LANDLORD_PALETTE = sns.color_palette("tab10")

# Threshold: show individual landlord lines when <= this many
_INDIVIDUAL_THRESHOLD = 10


def _plot_per_landlord_or_aggregate(
    ax: matplotlib.axes.Axes,
    market_df: pd.DataFrame,
    y_col: str,
    y_label: str,
) -> None:
    """
    Helper: plot a per-landlord metric as individual lines or aggregate band.

    Individual lines when <= _INDIVIDUAL_THRESHOLD landlords, otherwise
    shows mean line with min/max shaded band.
    """
    landlords = sorted(market_df["landlord_id"].unique())
    n_landlords = len(landlords)

    if n_landlords <= _INDIVIDUAL_THRESHOLD:
        # REVIEW(perf): Per-landlord boolean mask is O(N*L) — use groupby() for single-pass iteration.
        # Individual lines with legend
        for lid in landlords:
            subset = market_df[market_df["landlord_id"] == lid]
            ax.plot(
                subset["timestep"], subset[y_col],
                label=f"Landlord {lid}",
                color=LANDLORD_PALETTE[lid % len(LANDLORD_PALETTE)],
            )
        ax.legend(loc="best", fontsize=8)
    else:
        # Aggregate: mean + min/max band
        grouped = market_df.groupby("timestep")[y_col]
        mean = grouped.mean()
        lo = grouped.min()
        hi = grouped.max()
        ax.plot(mean.index, mean.to_numpy(), color="navy", linewidth=1.5, label="Mean")
        ax.fill_between(mean.index, lo.to_numpy(), hi.to_numpy(),
                        alpha=0.15, color="steelblue", label="Min-Max range")
        ax.legend(loc="best", fontsize=8)

    ax.set_ylabel(y_label)


# ---------------------------------------------------------------------------
# Tier A: Market Dynamics
# ---------------------------------------------------------------------------

def plot_price_trajectories(
    market_df: pd.DataFrame, marginal_cost: float = 350.0,
) -> matplotlib.figure.Figure:
    """A1. Price per landlord over time with marginal cost reference."""
    fig, ax = plt.subplots(figsize=(10, 5))

    _plot_per_landlord_or_aggregate(ax, market_df, "price", "Price ($/month)")

    # Marginal cost reference
    ax.axhline(marginal_cost, color="gray", linestyle="--", alpha=0.7,
               label=f"Marginal cost (${marginal_cost:.0f})")

    ax.set_xlabel("Timestep (months)")
    ax.set_title("Landlord Pricing Over Time")
    # Re-draw legend to include marginal cost line
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_occupancy_trajectories(
    market_df: pd.DataFrame, target_occupancy: float = 0.93,
) -> matplotlib.figure.Figure:
    """A2. Occupancy per landlord over time with target reference."""
    fig, ax = plt.subplots(figsize=(10, 5))

    _plot_per_landlord_or_aggregate(
        ax, market_df, "occupancy", "Occupancy (fraction of total tenants)",
    )

    # Target occupancy per landlord = total target / num landlords
    n_landlords = market_df["landlord_id"].nunique()
    target_per_landlord = target_occupancy / n_landlords
    ax.axhline(
        target_per_landlord, color="gray", linestyle="--", alpha=0.7,
        label=f"Target share ({target_per_landlord:.1%})",
    )

    ax.set_xlabel("Timestep (months)")
    ax.set_title("Landlord Occupancy Over Time")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_homeless_over_time(tenant_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """A3. Homeless population (landlord_id == -1) count per timestep."""
    fig, ax = plt.subplots(figsize=(10, 4))

    homeless = compute_homeless_count(tenant_df)
    ax.plot(homeless.index, homeless.to_numpy(), color="crimson", linewidth=1.5)
    ax.fill_between(homeless.index, homeless.to_numpy(), alpha=0.15, color="crimson")

    ax.set_xlabel("Timestep (months)")
    ax.set_ylabel("Homeless tenants")
    ax.set_title("Homeless Population Over Time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# REVIEW(zen): Default affordability_ratio=0.40 doesn't match SimulationConfig default of 0.50.
# Same mismatch in plot_consumer_surplus. Pass config values explicitly to avoid drift.
def plot_income_distribution(
    tenant_df: pd.DataFrame, initial_rent: float = 1000.0, affordability_ratio: float = 0.40,
) -> matplotlib.figure.Figure:
    """A4. Income distribution at timestep 0 with affordability threshold."""
    fig, ax = plt.subplots(figsize=(8, 5))

    # Income is fixed, just use timestep 0
    t0 = tenant_df[tenant_df["timestep"] == 0]
    monthly_income = t0["income"] / 12.0

    ax.hist(monthly_income, bins=50, density=True, alpha=0.6, color="steelblue", edgecolor="white")

    # Reference lines
    mean_inc = monthly_income.mean()
    median_inc = monthly_income.median()
    # Minimum income needed to afford initial rent
    min_income = initial_rent / affordability_ratio

    ax.axvline(mean_inc, color="green", linestyle="-", alpha=0.8, label=f"Mean (${mean_inc:,.0f})")
    ax.axvline(median_inc, color="orange", linestyle="-", alpha=0.8, label=f"Median (${median_inc:,.0f})")
    ax.axvline(min_income, color="red", linestyle="--", alpha=0.8,
               label=f"Min for ${initial_rent:.0f} rent (${min_income:,.0f})")

    ax.set_xlabel("Monthly Income ($)")
    ax.set_ylabel("Density")
    ax.set_title("Tenant Income Distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Tier B: Collusion & Competition Detection
# ---------------------------------------------------------------------------

def plot_price_convergence(market_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """B1. Price spread (max-min) and coefficient of variation over time."""
    spread_df = compute_price_spread(market_df)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Top: absolute spread
    ax1.plot(spread_df["timestep"], spread_df["spread"], color="darkorange", linewidth=1.5)
    ax1.fill_between(spread_df["timestep"], spread_df["spread"], alpha=0.15, color="darkorange")
    ax1.set_ylabel("Price Spread ($)")
    ax1.set_title("Price Convergence Indicators")
    ax1.grid(alpha=0.3)

    # Bottom: coefficient of variation
    ax2.plot(spread_df["timestep"], spread_df["cv"], color="purple", linewidth=1.5)
    ax2.fill_between(spread_df["timestep"], spread_df["cv"], alpha=0.15, color="purple")
    ax2.set_xlabel("Timestep (months)")
    ax2.set_ylabel("Coefficient of Variation")
    ax2.axhline(0.05, color="gray", linestyle="--", alpha=0.5, label="5% threshold")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def plot_price_correlation_heatmap(market_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """B2. Pairwise Pearson correlation of landlord price series."""
    corr = compute_price_correlation(market_df)
    n_landlords = len(corr)

    # Scale figure and annotations based on landlord count
    show_annot = n_landlords <= 15
    fig_size = max(6, n_landlords * 0.4)
    tick_fontsize = max(4, min(8, 100 // n_landlords))

    fig, ax = plt.subplots(figsize=(fig_size, fig_size - 1))
    sns.heatmap(
        corr, annot=show_annot, fmt=".2f" if show_annot else "",
        cmap="RdYlGn", center=0, vmin=-1, vmax=1, square=True, ax=ax,
        xticklabels=[f"L{i}" for i in corr.columns],
        yticklabels=[f"L{i}" for i in corr.index],
        annot_kws={"size": tick_fontsize} if show_annot else {},
    )
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.set_title("Landlord Price Correlation")
    fig.tight_layout()
    return fig


def plot_revenue_over_time(market_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """B3. Revenue per landlord over time."""
    fig, ax = plt.subplots(figsize=(10, 5))

    _plot_per_landlord_or_aggregate(ax, market_df, "revenue", "Revenue ($)")

    ax.set_xlabel("Timestep (months)")
    ax.set_title("Landlord Revenue Over Time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_markup_over_time(
    market_df: pd.DataFrame, marginal_cost: float = 350.0,
) -> matplotlib.figure.Figure:
    """B4. Price / marginal cost (markup) per landlord over time."""
    markup_df = compute_markup(market_df, marginal_cost)

    fig, ax = plt.subplots(figsize=(10, 5))

    # REVIEW(perf): Unnecessary DataFrame copy — markup_df already has timestep and landlord_id
    # columns from compute_markup. Just pass markup_df directly.
    # Use the same adaptive helper with a temp DataFrame
    temp = market_df[["timestep", "landlord_id"]].copy()
    temp["markup"] = markup_df["markup"]
    _plot_per_landlord_or_aggregate(ax, temp, "markup", "Markup (price / marginal cost)")

    # Competitive reference (price = marginal cost -> markup = 1.0)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.7, label="Competitive (markup = 1.0)")

    ax.set_xlabel("Timestep (months)")
    ax.set_title("Landlord Markup Over Time")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_hhi_over_time(market_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """B5. Herfindahl-Hirschman Index over time with concentration thresholds."""
    hhi = compute_hhi(market_df)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hhi.index, hhi.to_numpy(), color="teal", linewidth=1.5)

    # Standard DOJ/FTC concentration thresholds
    ax.axhline(2500, color="red", linestyle="--", alpha=0.5, label="Highly concentrated (2500)")
    ax.axhline(1500, color="orange", linestyle="--", alpha=0.5, label="Moderately concentrated (1500)")

    ax.set_xlabel("Timestep (months)")
    ax.set_ylabel("HHI")
    ax.set_title("Market Concentration (HHI) Over Time")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Tier C: Welfare & Distributional
# ---------------------------------------------------------------------------

def plot_rent_burden_distribution(tenant_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """C1. Rent-to-income ratio distribution at the final timestep."""
    final_step = tenant_df["timestep"].max()
    final = tenant_df[tenant_df["timestep"] == final_step]
    burden = compute_rent_burden(final)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(burden, bins=50, density=True, alpha=0.6, color="steelblue", edgecolor="white")

    # Burden thresholds
    ax.axvline(0.30, color="orange", linestyle="--", linewidth=1.5,
               label=f"Cost-burdened (30%): {(burden > 0.30).mean():.1%}")
    ax.axvline(0.50, color="red", linestyle="--", linewidth=1.5,
               label=f"Severely burdened (50%): {(burden > 0.50).mean():.1%}")

    ax.set_xlabel("Rent / Monthly Income")
    ax.set_ylabel("Density")
    ax.set_title(f"Rent Burden Distribution (t={final_step})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_rent_burden_over_time(tenant_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """C2. Mean/median rent burden over time with IQR band."""
    stats = compute_rent_burden_over_time(tenant_df)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(stats["timestep"], stats["mean"], color="navy", label="Mean", linewidth=1.5)
    ax.plot(stats["timestep"], stats["median"], color="steelblue", label="Median", linewidth=1.5)
    ax.fill_between(stats["timestep"], stats["q25"], stats["q75"],
                    alpha=0.15, color="steelblue", label="IQR")

    # Cost-burdened threshold
    ax.axhline(0.30, color="orange", linestyle="--", alpha=0.7, label="Cost-burdened (30%)")

    ax.set_xlabel("Timestep (months)")
    ax.set_ylabel("Rent / Monthly Income")
    ax.set_title("Rent Burden Over Time")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tenant_mobility(market_df: pd.DataFrame) -> matplotlib.figure.Figure:
    """C3. Tenant moves (churn) per timestep."""
    # Moves is reported per landlord per step; get unique per timestep
    moves = market_df.groupby("timestep")["moves"].first()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(moves.index, moves.to_numpy(), color="darkcyan", linewidth=1.5)
    ax.fill_between(moves.index, moves.to_numpy(), alpha=0.15, color="darkcyan")

    ax.set_xlabel("Timestep (months)")
    ax.set_ylabel("Tenant moves")
    ax.set_title("Tenant Mobility (Moves per Month)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_consumer_surplus(
    tenant_df: pd.DataFrame, affordability_ratio: float = 0.40,
) -> matplotlib.figure.Figure:
    """C4. Consumer surplus proxy (affordability headroom) over time."""
    surplus = compute_consumer_surplus(tenant_df, affordability_ratio)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(surplus["timestep"], surplus["mean_surplus"], color="forestgreen",
            label="Mean headroom", linewidth=1.5)
    ax.plot(surplus["timestep"], surplus["median_surplus"], color="limegreen",
            label="Median headroom", linewidth=1.5, linestyle="--")

    ax.axhline(0, color="red", linestyle=":", alpha=0.5, label="Zero headroom")

    ax.set_xlabel("Timestep (months)")
    ax.set_ylabel("Affordability Headroom ($)")
    ax.set_title("Consumer Surplus Proxy Over Time")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ===========================================================================
# D: Experiment-Level Plots (training logs and paired evaluations)
# ===========================================================================


def plot_training_metrics(plots_dir, training_log: list[dict], N: int,
                          treatment_mode: str = "two_level") -> None:
    """Generate training_metrics.png from an alternating-optimization training log."""
    from pathlib import Path
    plots_dir = Path(plots_dir)

    if not training_log:
        return

    plots_dir.mkdir(parents=True, exist_ok=True)

    epochs = [e.get("outer_epoch", i) for i, e in enumerate(training_log)]

    if treatment_mode == "partial":
        # Partial adoption: price spread, hub reward, adopted vs independent prices
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        # Adopted vs Independent prices
        ax0 = axes[0]
        adopted = [e.get("adopted_mean_price", float("nan")) for e in training_log]
        indep = [e.get("independent_mean_price", float("nan")) for e in training_log]
        ax0.plot(epochs, adopted, marker="o", markersize=4, linewidth=1.5,
                 color="#E69F00", label="Adopted (hub)")
        ax0.plot(epochs, indep, marker="s", markersize=4, linewidth=1.5,
                 color="#56B4E9", label="Independent")
        ax0.set_xlabel("Training epoch")
        ax0.set_ylabel("Mean price ($)")
        ax0.set_title("Adopted vs Independent Prices")
        ax0.legend(fontsize=8)
        ax0.grid(True, alpha=0.3)

        # Hub reward
        ax1 = axes[1]
        rewards = [e.get("hub_mean_reward", float("nan")) for e in training_log]
        ax1.plot(epochs, rewards, marker="o", markersize=4, linewidth=1.5, color="#56B4E9")
        ax1.set_xlabel("Training epoch")
        ax1.set_ylabel("Mean hub reward")
        ax1.set_title("Hub Reward")
        ax1.grid(True, alpha=0.3)

        # Vacancy rate
        ax2 = axes[2]
        vacancy = [e.get("vacancy_rate", float("nan")) for e in training_log]
        ax2.plot(epochs, vacancy, marker="o", markersize=4, linewidth=1.5, color="#009E73")
        ax2.set_xlabel("Training epoch")
        ax2.set_ylabel("Vacancy rate")
        ax2.set_title("Vacancy Rate")
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(True, alpha=0.3)

        fig.suptitle(f"Partial Adoption Training (N={N})", fontsize=12)
    else:
        # Two-level: compliance rate, hub reward, mean price
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        ax0 = axes[0]
        rates = [e.get("compliance_rate", float("nan")) for e in training_log]
        ax0.plot(epochs, rates, marker="o", markersize=4, linewidth=1.5, color="#009E73")
        ax0.set_xlabel("Training epoch")
        ax0.set_ylabel("Compliance rate")
        ax0.set_title("Compliance Rate")
        ax0.set_ylim(-0.05, 1.05)
        ax0.grid(True, alpha=0.3)

        ax1 = axes[1]
        rewards = [e.get("hub_mean_reward", float("nan")) for e in training_log]
        ax1.plot(epochs, rewards, marker="o", markersize=4, linewidth=1.5, color="#56B4E9")
        ax1.set_xlabel("Training epoch")
        ax1.set_ylabel("Mean hub reward")
        ax1.set_title("Hub Reward")
        ax1.grid(True, alpha=0.3)

        ax2 = axes[2]
        prices = [e.get("mean_price", float("nan")) for e in training_log]
        ax2.plot(epochs, prices, marker="o", markersize=4, linewidth=1.5, color="#E69F00")
        ax2.set_xlabel("Training epoch")
        ax2.set_ylabel("Mean price ($)")
        ax2.set_title("Mean Price")
        ax2.grid(True, alpha=0.3)

        fig.suptitle(f"Training Metrics (N={N})", fontsize=12)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(plots_dir / "training_metrics.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_experiment_price_trajectories(plots_dir, db_path,
                                       experiment_id: str, N: int,
                                       marginal_cost: float) -> None:
    """Generate price_trajectories.png from paired eval data in DuckDB."""
    import duckdb
    from pathlib import Path
    plots_dir = Path(plots_dir)

    plots_dir.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(str(db_path), read_only=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    for cond, cmap_name, label_prefix in [
        ("control", "Blues", "Control"),
        ("treatment", "YlOrRd", "Treatment"),
    ]:
        rows = conn.execute(
            "SELECT timestep, landlord_id, AVG(price) AS mean_price "
            "FROM experiment_panel "
            "WHERE experiment_id = ? AND condition = ? "
            "GROUP BY timestep, landlord_id "
            "ORDER BY landlord_id, timestep",
            [experiment_id, cond],
        ).fetchall()
        if not rows:
            continue

        # Group by landlord_id
        landlords: dict[int, tuple[list, list]] = {}
        for t, ll_id, price in rows:
            if ll_id not in landlords:
                landlords[ll_id] = ([], [])
            landlords[ll_id][0].append(t)
            landlords[ll_id][1].append(price)

        cmap = plt.get_cmap(cmap_name)
        n_ll = len(landlords)
        colors = [cmap(v) for v in np.linspace(0.3, 0.9, max(n_ll, 1))]
        for idx, (ll_id, (ts, prices)) in enumerate(sorted(landlords.items())):
            ax.plot(ts, prices, color=colors[idx], linewidth=1.0, alpha=0.8,
                    label=f"{label_prefix} LL {ll_id}")

    ax.axhline(y=marginal_cost, color="gray", linestyle="--", alpha=0.6,
               label=f"Marginal cost (${marginal_cost:.0f})")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Price ($)")
    ax.set_title(f"Price Trajectories: Control vs Treatment (N={N})")
    ax.legend(fontsize=6, ncol=4, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(plots_dir / "price_trajectories.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    conn.close()
