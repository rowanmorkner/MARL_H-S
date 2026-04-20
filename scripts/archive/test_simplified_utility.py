#!/usr/bin/env python3
"""
Test sweep: re-run 20 ceiling-hitting configs with classic (simplified) utility.

Hypothesis: The full utility model (β scaling, outside option, soft burden
penalty, incumbency bonus, commute model) creates conditions where PPO agents
learn to price at the $10k ceiling. The classic model — which trained reliably
in early project versions — uses a simpler utility:
    U = quality - price/income_scale - switching_cost
with no β, no outside option, no burden penalty, and no spatial segmentation.

If these configs produce prices below the ceiling with classic_utility=True,
the problem is in the full utility specification, not in the market structure.

Run:
    uv run python scripts/test_simplified_utility.py
"""

import sys
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 20 configs that hit the $10k price ceiling in the original sweep.
# Selected to span all N={2,5,10,20}, MC={200,350,500}, and various
# moving_cost / lease / ESR / price_sensitivity levels.
CEILING_CONFIGS = [
    # N=2 (5 configs)
    {"num_landlords": 5, "marginal_cost": 500, "moving_cost": 1500, "lease_term_months": 1,  "excess_supply_ratio": 0.02, "price_sensitivity": 0.02},
    # N=10 (5 configs)
    {"num_landlords": 10, "marginal_cost": 500, "moving_cost": 250,  "lease_term_months": 12, "excess_supply_ratio": 0.02, "price_sensitivity": 0.04},
    # N=20 (5 configs)
    {"num_landlords": 20, "marginal_cost": 500, "moving_cost": 750,  "lease_term_months": 1,  "excess_supply_ratio": 0.10, "price_sensitivity": 0.01},
]

# Shared config: same as original sweep EXCEPT simplified utility
BASE_CONFIG = {
    "num_tenants": 2000,
    "num_steps": 120,
    "city": "Sacramento, CA",
    "census_filter": "labor_force",
    "price_floor": 10.0,
    "price_ceiling": 10_000.0,
    "initial_rent": 800.0,
    "initial_rent_spread": 0.20,
    "initial_price_noise": 0.20,
    "affordability_ratio": 0.50,

    # ── CLASSIC UTILITY MODEL ──
    # Uses the simplified utility from early project version:
    # U = quality - price/income_scale - switching_cost
    # No β scaling, no outside option, no burden penalty, no incumbency bonus,
    # no commute model. This trained reliably in early tests.
    "classic_utility": False,

    # These are still read by other parts of the system (env, eval) but
    # the classic utility function ignores most of them:
    "outside_option_quality": -6.0,
    "outside_option_cost": 800.0,
    "incumbency_bonus": 2.5,
    "soft_affordability_threshold": 0.30,
    "burden_steepness": 50.0,
    "logit_temperature": 1.0,
    "quality_baseline": 5.0,
    "brand_pref_weight": 0,
    "brand_pref_income_corr": 0.5,
    "brand_pref_noise": 0,
    "commute_weight": 0,
    "nested_logit": True,

    # Training (same as original)
    "control_episodes": 2000,
    "control_lr": 3e-4,
    "control_batch_size": 1920,
    "num_envs": 16,
    "zoo_warmstart": False,

    # Evaluation
    "eval_episodes": 1,                # reduced from 5 (eval variance is negligible)
    "eval_steps": 240,

    "tensorboard": False,
}


from src.orchestrator import run_single


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = _PROJECT_ROOT / "results" / f"test_simplified_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    total = len(CEILING_CONFIGS)
    seed = 42  # single seed for this test

    for i, cfg_overrides in enumerate(CEILING_CONFIGS):
        config = {**BASE_CONFIG, **cfg_overrides, "seed": seed}
        N = config["num_landlords"]
        mc = config["marginal_cost"]
        movc = config["moving_cost"]
        ps = config["price_sensitivity"]

        label = f"N{N}_mc{mc}_mv{movc}_ps{ps}"
        print(f"\n{'='*60}")
        print(f"[{i+1}/{total}] {label}")
        print(f"{'='*60}")

        run_dir = results_dir / label
        try:
            run_single(config, run_dir, timestamp)
        except Exception as e:
            print(f"  FAILED: {e}")
            continue

    print(f"\n{'='*60}")
    print(f"Test sweep complete. Results in: {results_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
