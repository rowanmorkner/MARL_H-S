#!/usr/bin/env python3
"""
Unified orchestrator: train Control, train Treatment, evaluate, and visualize.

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
    # ── Market Structure ──
    "num_landlords": 20,              # N competing landlord agents
    "num_tenants": 2000,            # total tenant population
    "num_steps": 120,                 # episode length in months (120 = 10 years)
    "seed": [42, 123, 69, 420, 321, 573, 1228, 923, 456, 789, 101, 202, 303, 404, 505],                   # two seeds for consistency check

    # ── Economics ──
    "city": "Sacramento, CA",        # real income distribution from Census ACS (empty string = synthetic)
    "census_filter": "labor_force",       # "working_age" | "labor_force" | "all"
    "price_floor": 10.0,             # min rent landlords can charge ($/mo)
    "price_ceiling": 10_000.0,        # max rent landlords can charge ($/mo)
    "initial_rent": 800.0,           # list to sweep rent levels
    "initial_rent_spread": 0.50,      # ±fraction for per-episode rent randomization (0 = deterministic)
    "initial_price_noise": 0.25,      # ±fraction per-landlord dispersion around episode rent
    "marginal_cost": 350.0,           # landlord operating cost per unit ($/mo)
    "avg_yearly_income": 45_000.0,    # fallback when city is empty
    "moving_cost": 1500.0,            # one-time cost tenants pay to switch landlords ($)
    "affordability_ratio": 0.50,      # hard ceiling: max rent-to-income ratio (monthly)
    "lease_term_months": 12,          # standard lease duration; tenants can't move until expiry
    "excess_supply_ratio": 0.02,      # total units = tenants × (1 + ratio); higher = more vacancy

    # ── Tenant Decision Model (McFadden conditional logit) ──
    "price_sensitivity": 0.02,        # β on price/income; lower = more price-inelastic tenants
    "outside_option_quality": -6.0,   # utility of homelessness (negative = strongly avoided)
    "outside_option_cost": 800.0,     # monthly $ cost of the outside option (shelters, etc.)
    "incumbency_bonus": 2.5,          # extra utility for renewing at current landlord (status quo bias)
    "soft_affordability_threshold": 0.30,  # rent-to-income ratio where quadratic penalty kicks in
    "burden_steepness": 50.0,         # quadratic penalty coefficient above soft threshold
    "brand_pref_weight": 0.5,         # weight on tenant brand_pref × landlord quality interaction
    "brand_pref_income_corr": 0.5,  # SWEEP: income → quality sensitivity
    "brand_pref_noise": 0.3,        # SWEEP: idiosyncratic noise sigma
    "logit_temperature": 1.0,         # scales choice randomness; higher = more random
    "quality_baseline": 5.0,          # base housing quality (vs. outside option)
    "nested_logit": True,    # nested stay/move logit (steeper renewal curves)
    "nest_dissimilarity": 0.5,        # σ for move nest (0 < σ ≤ 1; lower = steeper stay/move)

    # ── Hub (Algorithmic Pricing Coordinator) ──
    # Set to False to run control-only (no hub training or paired evaluation)
    "hub": True,
    "hub_reward_variant": "total_profit",  # hub reward: "total_profit"|"linear"|"power_law"|"compliance_bonus"|"profit_delta"
    "hub_reward_alpha": 2.0,              # exponent for power_law reward variant
    "hub_compliance_threshold": 0.5,      # min compliance rate for compliance_bonus variant
    "hub_compliance_beta": 0.5,           # bonus magnitude for compliance_bonus variant
    "landlord_compliance_bonus": 0.00,    # added to landlord reward × compliance_score (0 = off)
    "hub_info_advantage": True,           # True: landlords lose market stats (4-dim obs); False: full obs + hub rec (6-dim)

    # ── Treatment Mode (ignored when hub=False) ──
    # "two_level": hub recommends, landlords decide (original MARL)
    # "direct":    hub sets all prices directly (RealPage model)
    # "partial":   hub controls K landlords, rest use frozen IPPO
    "treatment_mode": "two_level",
    "num_adopted": 5,                 # K: number of hub-controlled landlords (partial mode only)

    # ── Control Training ──
    "control_episodes": 2000,         # min needed for convergence 2000*120 = 240000
    "control_lr": 3e-4,              # PPO learning rate for control group
    "control_batch_size": 1920,      # PPO mini-batch size for control group

    # ── Treatment Training ──
    # Alternating optimization: freeze hub → train landlords → freeze landlords → train hub
    # Rollout counts auto-compute steps: landlord = rollouts × num_steps × N × num_envs
    #                                    hub      = rollouts × num_steps × hub_num_envs
    "outer_epochs": 200,              # number of alternating optimization rounds
    "landlord_rollouts": 3,           # PPO rollouts per landlord training phase
    "hub_rollouts": 3,                # PPO rollouts per hub training phase
    "treatment_lr": 3e-4,            # landlord PPO learning rate in treatment
    "hub_lr": 2e-4,                  # hub PPO learning rate
    "treatment_batch_size": 960,      # hub PPO mini-batch size (must divide n_steps × hub_num_envs)

    # ── Convergence (early stopping for alternating optimization) ──
    "convergence_window": 6,             # number of epochs to check over
    "reward_var_threshold": 0.03,         # stop if landlord reward variance < this
    "compliance_slope_threshold": 0.0,  # stop if compliance rate slope < this
    "price_cv_threshold": 0.02,           # stop if price coefficient of variation < this

    # ── Hub Architecture ──
    "hub_arch": "attention",          # "mlp" or "attention" (attention pools over N landlords)
    "hub_embed_dim": 32,              # embedding dimension for attention feature extractor
    "hub_num_heads": 2,               # number of self-attention heads

    # ── Shared ──
    "num_envs": 16,                   # parallel env copies for IPPO rollout collection
    "hub_num_envs": 64,               # parallel env copies for hub training (hub envs are
                                      # single-agent, so can be much higher than num_envs)
    "hub_device": "cpu",               # "cpu" or "cuda" — GPU only helps with large attention models
    "zoo_warmstart":False,    # load pretrained weights from models/zoo/
    "zoo_finetune_ratio": 0.50,       # fine-tune for x% of episodes when warm-starting

    # ── Evaluation ──
    "eval_episodes": 5,               # matched-seed episodes for paired control vs treatment eval
    "eval_steps": 240,                # episode length for evaluation runs (months)

    # ── Output ──
    "tensorboard": True,              # log training metrics to TensorBoard

    # ── Sweep ──
    # Set to True and use lists for any sweepable key to run a parameter sweep.
    # E.g. "marginal_cost": [350, 450], "num_landlords": [5, 10] → 4 runs (Cartesian product)
    "sweep": True,

    # Set to a sweep dir path to resume a paused/crashed sweep.
    # Ctrl+C during a sweep prints the exact value to paste here.
    # You can edit swept values before resuming — completed runs are
    # matched by parameter values, not grid index.
    "sweep_resume": None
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
