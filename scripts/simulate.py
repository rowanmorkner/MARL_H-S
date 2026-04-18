#!/usr/bin/env python3
"""
Unified orchestrator: train IPPO, evaluate, and visualize.

Edit the CONFIG dict below, then run:
    uv run python scripts/simulate.py

No CLI flags needed. Everything is controlled from CONFIG.
"""

import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path so `scripts.*` and `src.*` imports work
# regardless of how the script is invoked (uv run scripts/simulate.py, python scripts/simulate.py, etc.)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ============================================================================
# CONFIG — Edit this dict, then run the script. That's it.
# ============================================================================

CONFIG = {
    # ── Market Structure (SWEPT) ──
    "num_landlords": [2, 5, 10, 20],     # N competing landlord agents
    "num_tenants": 2000,              # total tenant population
    "num_steps": 120,                 # training episode length (months)
    "seed": 42,            # 3 seeds per config (power from cross-config variation)

    # ── Economics (SWEPT) ──
    "city": "Sacramento, CA",         # real income distribution from Census ACS
    "census_filter": "labor_force",            # SWEPT: lease duration
    "excess_supply_ratio": [0.02, 0.04, 0.07],          # SWEPT: vacancy buffer

    # ── Tenant Decision Model (McFadden conditional logit) ──
    "price_sensitivity": [0.01, 0.02],            # SWEPT: β — lower = more inelastic tenants
    "outside_option_quality": -6.0,
    "price_floor": 10.0,
    "price_ceiling": 10_000.0,
    "initial_rent": 800.0,
    "initial_rent_spread": 0.20,      # ±20% per-episode rent randomization
    "initial_price_noise": 0.20,      # ±20% per-landlord dispersion
    "marginal_cost": [200, 350, 500],                   # SWEPT: landlord operating cost
    "moving_cost": [750, 1500],                    # SWEPT: tenant switching cost
    "affordability_ratio": 0.50,
    "lease_term_months": [6],                    # SWEPT: lease duration
    "excess_supply_ratio": [0.02, 0.04, 0.07],          # SWEPT: vacancy buffer

    # ── Tenant Decision Model (McFadden conditional logit) ──
    "price_sensitivity": [0.01, 0.02],            # SWEPT: β — lower = more inelastic tenants
    "outside_option_quality": -6.0,
    "outside_option_cost": 800.0,
    "incumbency_bonus": 2.5,
    "soft_affordability_threshold": 0.30,
    "burden_steepness": 50.0,
    
    "brand_pref_weight": 0.0,         # disabled — removes quality differentiation
    "brand_pref_income_corr": 0.0,    # disabled — no income-correlated tastes
    "brand_pref_noise": 0.0,          # disabled — no idiosyncratic taste noise
    "commute_weight": 0.0,            # disabled — removes spatial monopoly power

    "logit_temperature": 1.0,
    "quality_baseline": 5.0,

    "nested_logit": False,            # flat logit (nested distorts with homogeneous alternatives)
    "classic_utility": False,         # use full McFadden model (not classic)

    # ── Training ──
    "control_episodes": 1500,
    "control_lr": 3e-4,
    "control_batch_size": 1920,
    "num_envs": 16,
    "zoo_warmstart": False,
    "zoo_finetune_ratio": 0.50,

    # ── Evaluation ──
    # 240-month eval; analysis uses last 120 months as steady state
    "eval_episodes": 1,
    "eval_steps": 240,

    # ── Output ──
    "tensorboard": False,             # off for sweeps (saves disk)

    # ── Sweep ──
    # Cartesian product: 4 N × 3 MC × 3 moving × 3 lease × 3 supply × 3 β × 3 seeds
    # = 2,916 runs
    "sweep": True,
    "sweep_resume": None,
 }


# ============================================================================
# Implementation — no need to edit below this line
# ============================================================================

from src.orchestrator import run_single
from src.sweep import run_sweep


def main() -> None:
    config = CONFIG
    if config.get("sweep", False):
        run_sweep(config)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        N = config["num_landlords"]
        if isinstance(N, list):
            N = N[0]
        results_dir = _PROJECT_ROOT / "results" / f"sim_{N}ll_{timestamp}"
        run_single(config, results_dir, timestamp)


if __name__ == "__main__":
    main()
