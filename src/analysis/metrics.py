"""
Pure computation functions for market analysis metrics.

All functions operate on pandas DataFrames and return numeric results.
Kept separate from plotting so metrics can be used in parameter sweeps
or exported to summary tables without importing matplotlib.
"""

import numpy as np
import pandas as pd


def compute_hhi(market_df: pd.DataFrame) -> pd.Series:
    """
    Herfindahl-Hirschman Index per timestep from occupancy shares.

    HHI = sum(share_i^2) * 10000, where share_i = occupancy_i / total_occupancy.
    Standard thresholds: <1500 unconcentrated, 1500-2500 moderate, >2500 concentrated.

    Returns:
        Series indexed by timestep with HHI values.
    """
    # Compute total occupancy per timestep
    totals = market_df.groupby("timestep")["occupancy"].transform("sum")
    # Market share per landlord per timestep
    shares = market_df["occupancy"] / totals.replace(0, np.nan)
    shares_sq = shares ** 2
    # Sum squared shares per timestep → HHI (scaled to 10000)
    hhi = shares_sq.groupby(market_df["timestep"]).sum() * 10_000
    return hhi


def compute_markup(market_df: pd.DataFrame, marginal_cost: float) -> pd.DataFrame:
    """
    Price-to-marginal-cost ratio (Lerner-style markup) per landlord per timestep.

    Returns:
        DataFrame with columns: timestep, landlord_id, markup.
    """
    result = market_df[["timestep", "landlord_id"]].copy()
    result["markup"] = market_df["price"] / marginal_cost  # REVIEW(bug): No guard against marginal_cost=0 → ZeroDivisionError.
    return result


def compute_rent_burden(tenant_df: pd.DataFrame) -> pd.Series:
    """
    Rent-to-income ratio for housed tenants (landlord_id >= 0).

    rent_burden = current_rent / (income / 12)

    Returns:
        Series of rent burden values (one per housed tenant row).
    """
    housed = tenant_df[tenant_df["landlord_id"] >= 0].copy()
    monthly_income = housed["income"] / 12.0
    burden = housed["current_rent"] / monthly_income.replace(0, np.nan)
    return burden


def compute_rent_burden_over_time(tenant_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate rent burden statistics per timestep for housed tenants.

    Returns:
        DataFrame with columns: timestep, mean, median, q25, q75.
    """
    housed = tenant_df[tenant_df["landlord_id"] >= 0].copy()
    # REVIEW(bug): Zero-income tenants produce inf/NaN burden — add .replace(0, np.nan) like compute_rent_burden does.
    housed["burden"] = housed["current_rent"] / (housed["income"] / 12.0)

    stats = housed.groupby("timestep")["burden"].agg(
        mean="mean", median="median",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
    ).reset_index()
    return stats


def compute_price_correlation(market_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise Pearson correlation of landlord price series over time.

    Returns:
        Square DataFrame (landlord_id x landlord_id) of correlation values.
    """
    # Pivot: rows=timestep, columns=landlord_id, values=price
    price_wide = market_df.pivot(index="timestep", columns="landlord_id", values="price")
    return price_wide.corr()


def compute_price_spread(market_df: pd.DataFrame) -> pd.DataFrame:
    """
    Price spread and coefficient of variation across landlords per timestep.

    Returns:
        DataFrame with columns: timestep, spread (max-min), cv (std/mean).
    """
    grouped = market_df.groupby("timestep")["price"]
    stats = pd.DataFrame({
        "spread": grouped.max() - grouped.min(),
        "cv": grouped.std() / grouped.mean(),
    })
    return stats.reset_index()


def compute_convergence_step(market_df: pd.DataFrame, skip_initial: int = 3) -> int:
    """
    First timestep (after initial divergence) where price spread < 5% of mean price.

    Skips the first `skip_initial` steps since all landlords typically start at the
    same price (trivial convergence). We want to detect re-convergence after prices
    have had time to diverge.

    Returns:
        Timestep index, or -1 if convergence never reached.
    """
    grouped = market_df.groupby("timestep")["price"]
    spread = grouped.max() - grouped.min()
    mean_price = grouped.mean()
    ratio = spread / mean_price.replace(0, np.nan)

    # Skip early steps where prices haven't diverged yet
    ratio = ratio[ratio.index >= skip_initial]
    converged = ratio[ratio < 0.05]
    if converged.empty:
        return -1
    return int(converged.index[0])


def compute_homeless_count(tenant_df: pd.DataFrame) -> pd.Series:
    """
    Count of homeless tenants (landlord_id == -1) per timestep.

    Returns:
        Series indexed by timestep.
    """
    homeless = tenant_df[tenant_df["landlord_id"] == -1]
    return homeless.groupby("timestep").size()


# REVIEW(zen): Default affordability_ratio=0.40 doesn't match SimulationConfig default of 0.50.
# This inconsistency affects consumer surplus and summary_stats calculations.
def compute_consumer_surplus(tenant_df: pd.DataFrame, affordability_ratio: float = 0.40) -> pd.DataFrame:
    """
    Consumer surplus proxy: affordability headroom for housed tenants.

    headroom = (income * affordability_ratio / 12) - current_rent

    Returns:
        DataFrame with columns: timestep, mean_surplus, median_surplus.
    """
    housed = tenant_df[tenant_df["landlord_id"] >= 0].copy()
    housed["surplus"] = (housed["income"] * affordability_ratio / 12.0) - housed["current_rent"]

    stats = housed.groupby("timestep")["surplus"].agg(
        mean_surplus="mean", median_surplus="median",
    ).reset_index()
    return stats


def summary_stats(
    tenant_df: pd.DataFrame,
    market_df: pd.DataFrame,
    marginal_cost: float = 350.0,
    affordability_ratio: float = 0.40,
) -> dict:
    """
    Compute a dictionary of final-state summary metrics for the simulation.

    Returns dict with keys like 'final_prices', 'mean_markup', 'final_hhi', etc.
    """
    final_step = market_df["timestep"].max()
    final_market = market_df[market_df["timestep"] == final_step]
    final_tenants = tenant_df[tenant_df["timestep"] == final_step]

    # Prices and markup
    final_prices = dict(zip(
        final_market["landlord_id"].astype(int),
        final_market["price"].round(2),
    ))
    markups = final_market["price"] / marginal_cost
    mean_markup = float(markups.mean())

    # HHI
    total_occ = final_market["occupancy"].sum()
    shares = final_market["occupancy"] / total_occ if total_occ > 0 else final_market["occupancy"]
    final_hhi = float((shares ** 2).sum() * 10_000)

    # Price correlation (average off-diagonal)
    corr = compute_price_correlation(market_df)
    mask = ~np.eye(len(corr), dtype=bool)
    avg_corr = float(corr.values[mask].mean()) if mask.sum() > 0 else 0.0

    # Homeless rate
    n_homeless = int((final_tenants["landlord_id"] == -1).sum())
    n_total = len(final_tenants)
    homeless_rate = n_homeless / n_total if n_total > 0 else 0.0

    # Rent burden
    housed = final_tenants[final_tenants["landlord_id"] >= 0]
    if len(housed) > 0:
        monthly_income = (housed["income"] / 12.0).replace(0, np.nan)
        burden = housed["current_rent"] / monthly_income
        mean_burden = float(burden.mean())
        pct_burdened = float((burden > 0.30).mean())
    else:
        mean_burden = 0.0
        pct_burdened = 0.0

    # Convergence
    conv_step = compute_convergence_step(market_df)

    # Total moves
    # REVIEW(zen): .first() assumes "moves" is uniform across all landlords per timestep.
    # If it's per-landlord, this undercounts. Verify semantics or use .max() / .sum().
    total_moves = int(market_df.groupby("timestep")["moves"].first().sum())

    return {
        "final_step": final_step,
        "final_prices": final_prices,
        "mean_markup": round(mean_markup, 3),
        "final_hhi": round(final_hhi, 1),
        "avg_price_correlation": round(avg_corr, 3),
        "homeless_count": n_homeless,
        "homeless_rate": round(homeless_rate, 4),
        "mean_rent_burden": round(mean_burden, 3),
        "pct_cost_burdened_30": round(pct_burdened, 4),
        "convergence_step": conv_step,
        "total_moves": total_moves,
    }


# ---------------------------------------------------------------------------
# Experiment panel metrics (used by diagnostic_report.py)
# ---------------------------------------------------------------------------


def compute_lerner_index(price: pd.Series, marginal_cost: float) -> pd.Series:
    """
    Lerner Index: (P - MC) / P.

    Measures market power; 0 = perfect competition, approaching 1 = monopoly.
    Guards against zero prices by replacing them with NaN.

    Args:
        price: Series of prices.
        marginal_cost: Constant marginal cost per unit.

    Returns:
        Series of Lerner Index values.
    """
    safe_price = price.replace(0, np.nan)
    return (safe_price - marginal_cost) / safe_price


def compute_compliance_rate(panel_df: pd.DataFrame) -> float:
    """
    Overall compliance rate from treatment-condition panel data.

    Filters to treatment rows where 'complied' is not null, then
    computes the mean.

    Args:
        panel_df: DataFrame with 'condition' and 'complied' columns.

    Returns:
        Compliance rate as a float in [0, 1], or NaN if no treatment rows.
    """
    treatment = panel_df[panel_df["condition"] == "treatment"]
    complied = treatment["complied"].dropna()
    if complied.empty:
        return float("nan")
    return float(complied.mean())


def compute_price_premium(panel_df: pd.DataFrame) -> float:
    """
    Price premium of treatment over control: (mean_treatment - mean_control) / mean_control.

    Args:
        panel_df: DataFrame with 'condition' and 'price' columns.

    Returns:
        Fractional price premium, or NaN if control mean is zero / missing.
    """
    control_mean = panel_df.loc[panel_df["condition"] == "control", "price"].mean()
    treatment_mean = panel_df.loc[panel_df["condition"] == "treatment", "price"].mean()
    if pd.isna(control_mean) or control_mean == 0:
        return float("nan")
    return float((treatment_mean - control_mean) / control_mean)
