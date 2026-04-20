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

# Sweep grid (post-pivot, Calvano-style IPPO study):
#   num_landlords (4) x policy_mode (2) x price_sensitivity (3) x seed (5)
#   = 120 runs
#
# Trimmed from the earlier 2916-run design (4 N x 3 MC x 3 moving x 3 lease
# x 3 supply x 3 β x 3 seeds). Rationale:
#   - num_landlords is the headline market-structure axis.
#   - policy_mode contrasts shared-weights IPPO vs fully independent agents
#     (the new experimental dimension; independent mode is 2-6x slower).
#   - price_sensitivity (β) is the retained friction dimension because
#     tenant demand elasticity directly determines the Nash-to-monopoly gap
#     that collusion detection measures. Other frictions (moving_cost,
#     lease_term_months, excess_supply_ratio, marginal_cost) are fixed at
#     sensible single values and can be revisited in follow-up sweeps.
#   - 5 seeds per config for variance estimates.

CONFIG = {
    # ── Market Structure (SWEPT) ──
    "num_landlords": [2, 5, 10, 20],     # SWEPT: N competing landlord agents
    "num_tenants": 2000,
    "num_steps": 120,        # episode length; also used for eval + PPO rollouts
    "seed": [0, 1, 2],       # random seeds for sweep; can be a single int for a one-off run

    # ── Policy (SWEPT — new headline contrast) ──
    # "shared": single PPO policy shared across N landlords (existing default)
    # "independent": N separate PPO policies, one per landlord (true IPPO)
    "policy_mode": "shared" ,

    # ── Economics ──
    "city": "Sacramento, CA",
    "census_filter": "labor_force",
    "excess_supply_ratio": [0.02, 0.04, 0.07],   # SWEPT
    "marginal_cost": [200, 350, 500],            # SWEPT
    "moving_cost": [750, 1500],                  # SWEPT
    "lease_term_months": [1, 3, 6],
    "affordability_ratio": 0.50,

    # ── Tenant Decision Model (McFadden conditional logit) ──
    "price_sensitivity": [0.01, 0.02],  # SWEPT: β — demand elasticity
    "outside_option_quality": -6.0,
    "outside_option_cost": 800.0,
    "incumbency_bonus": 2.5,
    "soft_affordability_threshold": 0.30,
    "burden_steepness": 50.0,

    "price_floor": 10.0,
    "price_ceiling": 10_000.0,
    "initial_rent": 800.0,
    "initial_rent_spread": 0.20,
    "initial_price_noise": 0.20,
    "price_norm": 1000.0,                # log-obs anchor; keep aligned with initial_rent
    "reward_shaping_coef": 5.0,          # per-step Δoccupancy term: decouples signal from lease-expiry lag

    "brand_pref_weight": 0.0,
    "brand_pref_income_corr": 0.0,
    "brand_pref_noise": 0.0,
    "commute_weight": 0.0,

    "logit_temperature": 1.0,
    "quality_baseline": 5.0,

    "nested_logit": False,
    "classic_utility": False,

    # ── Training ──
    # Set gradient_updates (preferred) and the trainer back-computes the
    # number of episodes needed so each policy network sees this many PPO
    # mini-batch updates — same convergence budget whether policy_mode is
    # "shared" (1 policy, N× data per rollout) or "independent" (N policies,
    # 1/N data per rollout). control_episodes is ignored when this is set.
    "gradient_updates": 5_000,
    "control_episodes": 10_000,          # fallback if gradient_updates is None
    "control_lr": 3e-4,
    "control_batch_size": 1920,
    "num_envs": 16,
    "zoo_warmstart": False,
    "zoo_finetune_ratio": 0.50,
    # rollout_steps is an optional override; when unset, PPO rollout length = num_steps.

    # ── Evaluation ──
    "eval_episodes": 1,
    # eval episode length = num_steps (set above).

    # ── Output ──
    "tensorboard": True,

    # ── Sweep ──
    "sweep": True,  # set True to run a sweep; False to run a single config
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
