#!/usr/bin/env python3
"""
Run a single sweep configuration: train control, train treatment, evaluate.

Called by the GitHub Actions sweep workflow with a config JSON string.
Outputs results to a directory that gets uploaded as an artifact.

Usage:
    uv run python scripts/sweep_single.py \
        --num-landlords 10 \
        --reward-variant power_law \
        --compliance-bonus 0.05 \
        --info-advantage true \
        --output-dir results/sweep_job
"""

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# Shared economic/training defaults (same as sweep_configs.py BASE_CONFIG)
BASE_CONFIG = {
    "num_tenants": 1000,
    "num_steps": 120,
    "seed": 42,
    "initial_rent": 1000.0,
    "marginal_cost": 350.0,
    "avg_yearly_income": 65_000.0,
    "moving_cost": 1500.0,
    "affordability_ratio": 0.50,
    "lease_term_months": 3,
    "excess_supply_ratio": 0.05,
    "initial_price_noise": 0.30,
    "price_sensitivity": 0.05,
    "outside_option_quality": -2.0,
    "outside_option_cost": 800.0,
    "incumbency_bonus": 0.3,
    "soft_affordability_threshold": 0.30,
    "burden_steepness": 50.0,
    "brand_pref_weight": 0.5,
    "logit_temperature": 1.0,
    "quality_baseline": 5.0,
    "hub_reward_alpha": 2.0,
    "hub_compliance_threshold": 0.5,
    "hub_compliance_beta": 0.5,
    "control_episodes": 1000,
    "control_lr": 3e-4,
    "outer_epochs": 15,
    "landlord_steps": 75_000,
    "hub_steps": 75_000,
    "treatment_lr": 3e-4,
    "hub_lr": 3e-4,
    "treatment_batch_size": 960,
    "convergence_window": 8,
    "reward_var_threshold": 0.01,
    "compliance_slope_threshold": 0.001,
    "price_cv_threshold": 0.02,
    "hub_arch": "attention",
    "hub_embed_dim": 32,
    "hub_num_heads": 2,
    "num_envs": 2,  # CI runners have 2-4 cores
    "eval_episodes": 5,
    "eval_steps": 120,
    "tensorboard": False,
}


def _build_configs(config: dict):
    from src.config import SimulationConfig
    from src.training import TrainingConfig

    sim_config = SimulationConfig(
        num_landlords=config["num_landlords"],
        num_tenants=config["num_tenants"],
        num_steps=config["num_steps"],
        seed=config["seed"],
        initial_rent=config["initial_rent"],
        marginal_cost=config["marginal_cost"],
        avg_yearly_income=config["avg_yearly_income"],
        moving_cost=config["moving_cost"],
        affordability_ratio=config["affordability_ratio"],
        lease_term_months=config["lease_term_months"],
        excess_supply_ratio=config["excess_supply_ratio"],
        initial_price_noise=config["initial_price_noise"],
        price_sensitivity=config["price_sensitivity"],
        outside_option_quality=config["outside_option_quality"],
        outside_option_cost=config["outside_option_cost"],
        incumbency_bonus=config["incumbency_bonus"],
        soft_affordability_threshold=config["soft_affordability_threshold"],
        burden_steepness=config["burden_steepness"],
        brand_pref_weight=config["brand_pref_weight"],
        logit_temperature=config["logit_temperature"],
        quality_baseline=config["quality_baseline"],
        hub_reward_variant=config["hub_reward_variant"],
        hub_reward_alpha=config["hub_reward_alpha"],
        hub_compliance_threshold=config["hub_compliance_threshold"],
        hub_compliance_beta=config["hub_compliance_beta"],
        landlord_compliance_bonus=config["landlord_compliance_bonus"],
        hub_info_advantage=config["hub_info_advantage"],
    )

    control_train_config = TrainingConfig(
        episodes=config["control_episodes"],
        learning_rate=config["control_lr"],
    )

    treatment_episodes = max(
        1,
        config["landlord_steps"] // (config["num_steps"] * config["num_landlords"]),
    )
    treatment_train_config = TrainingConfig(
        episodes=treatment_episodes,
        learning_rate=config["treatment_lr"],
        batch_size=config["treatment_batch_size"],
    )

    return sim_config, control_train_config, treatment_train_config


def main():
    parser = argparse.ArgumentParser(description="Run a single sweep config")
    parser.add_argument("--num-landlords", type=int, required=True)
    parser.add_argument("--reward-variant", type=str, required=True)
    parser.add_argument("--compliance-bonus", type=float, required=True)
    parser.add_argument("--info-advantage", type=str, required=True,
                        help="'true' or 'false'")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    info_adv = args.info_advantage.lower() == "true"
    n_ll = args.num_landlords
    variant = args.reward_variant
    bonus = args.compliance_bonus
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    adv_str = "info" if info_adv else "full"
    bonus_str = f"b{bonus:.2f}".replace(".", "")
    label = f"N{n_ll}_{variant}_{bonus_str}_{adv_str}"

    config = {
        **BASE_CONFIG,
        "num_landlords": n_ll,
        "hub_reward_variant": variant,
        "landlord_compliance_bonus": bonus,
        "hub_info_advantage": info_adv,
    }

    # Save config
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    from src.training import train_ippo
    from scripts.train_two_level import train_two_level
    from scripts.run_experiment import run_experiment

    print(f"{'=' * 60}")
    print(f"SWEEP JOB: {label}")
    print(f"  N={n_ll}, variant={variant}, bonus={bonus}, info_adv={info_adv}")
    print(f"{'=' * 60}")

    # ── Train Control ──
    control_dir = output_dir / "control"
    control_dir.mkdir(parents=True, exist_ok=True)

    sim_config, control_train_config, _ = _build_configs({
        **config, "hub_info_advantage": True,
    })

    print("\nTraining Control...")
    t0 = time.perf_counter()
    control_results = train_ippo(
        sim_config=sim_config,
        train_config=control_train_config,
        save_dir=control_dir,
        verbose=1,
        num_vec_envs=config["num_envs"],
    )
    ctrl_time = time.perf_counter() - t0
    print(f"  Control: {ctrl_time:.1f}s, reward={control_results['total_eval_reward']:.4f}")

    control_model_path = control_dir / "ippo_model.zip"

    # ── Train Treatment ──
    treatment_dir = output_dir / "treatment"
    treatment_dir.mkdir(parents=True, exist_ok=True)

    sim_config, _, treatment_train_config = _build_configs(config)

    if config["hub_arch"] == "attention":
        from src.agents.hub_attention import HubAttentionExtractor
        hub_policy_kwargs = dict(
            features_extractor_class=HubAttentionExtractor,
            features_extractor_kwargs={
                "num_landlords": n_ll,
                "embed_dim": config["hub_embed_dim"],
                "num_heads": config["hub_num_heads"],
            },
            net_arch=[64, 64],
        )
    else:
        hub_policy_kwargs = None

    print("\nTraining Treatment...")
    t1 = time.perf_counter()
    treatment_results = train_two_level(
        sim_config=sim_config,
        train_config=treatment_train_config,
        save_dir=treatment_dir,
        outer_epochs=config["outer_epochs"],
        landlord_steps=config["landlord_steps"],
        hub_steps=config["hub_steps"],
        hub_lr=config["hub_lr"],
        batch_size=config["treatment_batch_size"],
        num_envs=config["num_envs"],
        warm_start_path=control_model_path,
        convergence_window=config["convergence_window"],
        reward_var_threshold=config["reward_var_threshold"],
        compliance_slope_threshold=config["compliance_slope_threshold"],
        price_cv_threshold=config["price_cv_threshold"],
        hub_policy_kwargs=hub_policy_kwargs,
    )
    treat_time = time.perf_counter() - t1

    training_log = treatment_results["training_log"]

    # ── Evaluate ──
    eval_sim_config, _, _ = _build_configs(config)
    eval_sim_config.num_steps = config["eval_steps"]

    db_path = output_dir / "eval.duckdb"
    experiment_id = f"sweep_{label}"

    print("\nEvaluating...")
    total_rows = run_experiment(
        control_model_path=str(control_model_path),
        treatment_dir=str(treatment_dir),
        config=eval_sim_config,
        episodes=config["eval_episodes"],
        experiment_id=experiment_id,
        db_path=db_path,
    )

    # ── Write summary ──
    final = training_log[-1] if training_log else {}
    summary = {
        "label": label,
        "num_landlords": n_ll,
        "variant": variant,
        "bonus": bonus,
        "info_adv": info_adv,
        "experiment_id": experiment_id,
        "converged": treatment_results["converged"],
        "converge_reason": treatment_results.get("converge_reason", ""),
        "epochs_run": len(training_log),
        "control_time_s": round(ctrl_time, 1),
        "treatment_time_s": round(treat_time, 1),
        "compliance_rate": final.get("compliance_rate", 0.0),
        "mean_price": final.get("mean_price", 0.0),
        "price_cv": final.get("price_cv", 0.0),
        "hub_mean_reward": final.get("hub_mean_reward", 0.0),
        "vacancy_rate": final.get("vacancy_rate", 0.0),
        "hhi": final.get("hhi", 0.0),
        "eval_rows": total_rows,
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"DONE: {label}")
    print(f"  compliance={summary['compliance_rate']:.3f}, "
          f"price=${summary['mean_price']:.0f}, "
          f"hub_reward={summary['hub_mean_reward']:.4f}")
    print(f"  control={ctrl_time:.0f}s, treatment={treat_time:.0f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
