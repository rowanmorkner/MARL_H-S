#!/usr/bin/env python3
"""
Overnight configuration sweep across market structure and mechanism design.

Sweep dimensions:
  - num_landlords:  market concentration (fewer = easier to coordinate)
  - reward_variant: hub objective function
  - compliance_bonus: landlord incentive to follow hub
  - info_advantage: whether hub controls landlords' market information

Trains one Control model per num_landlords, then runs all Treatment configs
for that N, evaluates, and generates a summary comparison table + CSV.

Usage:
    uv run python scripts/sweep_configs.py

Results are crash-safe: manifest.json is updated after every config.
"""

import json
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ============================================================================
# Sweep grid — edit these lists to change what gets swept
# ============================================================================

NUM_LANDLORDS = [5, 10, 20]
REWARD_VARIANTS = ["linear", "power_law", "profit_delta"]
COMPLIANCE_BONUSES = [0.0, 0.05]
INFO_ADVANTAGES = [True, False]

# 3 × 3 × 2 × 2 = 36 treatment configs + 3 controls ≈ 11 hours

# ============================================================================
# Base config (shared defaults, overridden per sweep cell)
# ============================================================================

BASE_CONFIG = {
    # ── Market Structure ──
    "num_tenants": 1000,
    "num_steps": 120,
    "seed": 42,

    # ── Economics ──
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

    # ── Hub (defaults, overridden per config) ──
    "hub_reward_variant": "linear",
    "hub_reward_alpha": 2.0,
    "hub_compliance_threshold": 0.5,
    "hub_compliance_beta": 0.5,
    "landlord_compliance_bonus": 0.0,
    "hub_info_advantage": True,

    # ── Control Training ──
    "control_episodes": 1000,
    "control_lr": 3e-4,

    # ── Treatment Training ──
    "outer_epochs": 15,
    "landlord_steps": 75_000,
    "hub_steps": 75_000,
    "treatment_lr": 3e-4,
    "hub_lr": 3e-4,
    "treatment_batch_size": 960,

    # ── Convergence ──
    "convergence_window": 8,
    "reward_var_threshold": 0.01,
    "compliance_slope_threshold": 0.001,
    "price_cv_threshold": 0.02,

    # ── Hub Architecture ──
    "hub_arch": "attention",
    "hub_embed_dim": 32,
    "hub_num_heads": 2,

    # ── Shared ──
    "num_envs": 8,

    # ── Evaluation ──
    "eval_episodes": 5,
    "eval_steps": 120,

    # ── Output ──
    "tensorboard": False,  # Save disk space during sweep
}


def _build_configs(config: dict):
    """Build SimulationConfig and TrainingConfigs from a config dict."""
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


def _config_label(n_ll: int, variant: str, bonus: float, info_adv: bool) -> str:
    """Short label for a config combo."""
    adv = "info" if info_adv else "full"
    bonus_str = f"b{bonus:.2f}".replace(".", "")
    return f"N{n_ll}_{variant}_{bonus_str}_{adv}"


def main() -> None:
    from src.training import TrainingConfig, train_ippo
    from scripts.train_two_level import train_two_level
    from scripts.run_experiment import run_experiment

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = _PROJECT_ROOT / "results" / f"sweep_{timestamp}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    db_path = sweep_dir / "sweep.duckdb"

    # Build full combo list
    treatment_combos = list(product(
        NUM_LANDLORDS, REWARD_VARIANTS, COMPLIANCE_BONUSES, INFO_ADVANTAGES,
    ))
    total_configs = len(treatment_combos)
    n_controls = len(NUM_LANDLORDS)

    print("=" * 60)
    print(f"OVERNIGHT SWEEP: {total_configs} treatment configs + {n_controls} controls")
    print("=" * 60)
    print(f"  num_landlords:      {NUM_LANDLORDS}")
    print(f"  Reward variants:    {REWARD_VARIANTS}")
    print(f"  Compliance bonuses: {COMPLIANCE_BONUSES}")
    print(f"  Info advantage:     {INFO_ADVANTAGES}")
    print(f"  Training: {BASE_CONFIG['outer_epochs']} epochs × "
          f"{BASE_CONFIG['landlord_steps']//1000}k landlord + "
          f"{BASE_CONFIG['hub_steps']//1000}k hub steps")
    print(f"  Sweep dir: {sweep_dir}")
    print(f"  DB: {db_path}")
    print()

    # Save sweep manifest (updated incrementally)
    manifest = {
        "timestamp": timestamp,
        "num_treatment_configs": total_configs,
        "num_controls": n_controls,
        "base_config": BASE_CONFIG,
        "grid": {
            "num_landlords": NUM_LANDLORDS,
            "reward_variants": REWARD_VARIANTS,
            "compliance_bonuses": COMPLIANCE_BONUSES,
            "info_advantages": INFO_ADVANTAGES,
        },
        "control_results": {},
        "results": [],
    }

    sweep_start = time.perf_counter()
    config_idx = 0

    # ==================================================================
    # Outer loop: one Control per num_landlords
    # ==================================================================
    for n_ll in NUM_LANDLORDS:
        # Train Control for this N
        control_config = {
            **BASE_CONFIG,
            "num_landlords": n_ll,
            "hub_info_advantage": True,
        }
        sim_config, control_train_config, _ = _build_configs(control_config)

        control_dir = sweep_dir / f"control_N{n_ll}"
        control_dir.mkdir(parents=True, exist_ok=True)

        print()
        print("=" * 60)
        print(f"CONTROL: N={n_ll} landlords")
        print("=" * 60)
        t0 = time.perf_counter()

        control_results = train_ippo(
            sim_config=sim_config,
            train_config=control_train_config,
            save_dir=control_dir,
            verbose=1,
            num_vec_envs=BASE_CONFIG["num_envs"],
        )

        ctrl_time = time.perf_counter() - t0
        print(f"\n  Control N={n_ll}: {ctrl_time:.1f}s, "
              f"eval_reward={control_results['total_eval_reward']:.4f}")

        control_model_path = control_dir / "ippo_model.zip"
        manifest["control_results"][str(n_ll)] = {
            "eval_reward": control_results["total_eval_reward"],
            "training_time_s": round(ctrl_time, 1),
            "model_path": str(control_model_path),
        }

        # Save manifest after control
        with open(sweep_dir / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        # ==============================================================
        # Inner loop: all treatment combos for this N
        # ==============================================================
        n_combos_for_n = list(product(
            REWARD_VARIANTS, COMPLIANCE_BONUSES, INFO_ADVANTAGES,
        ))

        for variant, bonus, info_adv in n_combos_for_n:
            config_idx += 1
            label = _config_label(n_ll, variant, bonus, info_adv)
            config = {
                **BASE_CONFIG,
                "num_landlords": n_ll,
                "hub_reward_variant": variant,
                "landlord_compliance_bonus": bonus,
                "hub_info_advantage": info_adv,
            }

            elapsed = time.perf_counter() - sweep_start
            print()
            print("#" * 60)
            print(f"CONFIG {config_idx}/{total_configs}: {label}  "
                  f"[{elapsed / 3600:.1f}h elapsed]")
            print(f"  N={n_ll}, variant={variant}, bonus={bonus}, "
                  f"info_adv={info_adv}")
            print("#" * 60)

            config_dir = sweep_dir / label
            treatment_dir = config_dir / "treatment"
            treatment_dir.mkdir(parents=True, exist_ok=True)

            with open(config_dir / "config.json", "w") as f:
                json.dump(config, f, indent=2, default=str)

            sim_config, _, treatment_train_config = _build_configs(config)

            # Build hub policy kwargs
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

            # ── Train Treatment ──
            t_start = time.perf_counter()
            try:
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
            except Exception as e:
                print(f"\n  ERROR training {label}: {e}")
                import traceback
                traceback.print_exc()
                manifest["results"].append({
                    "label": label,
                    "num_landlords": n_ll,
                    "variant": variant,
                    "bonus": bonus,
                    "info_adv": info_adv,
                    "error": str(e),
                })
                with open(sweep_dir / "manifest.json", "w") as f:
                    json.dump(manifest, f, indent=2, default=str)
                continue

            training_log = treatment_results["training_log"]
            t_train = time.perf_counter() - t_start

            # ── Evaluate ──
            eval_sim_config, _, _ = _build_configs(config)
            eval_sim_config.num_steps = config["eval_steps"]

            experiment_id = f"sweep_{label}_{timestamp}"

            try:
                total_rows = run_experiment(
                    control_model_path=str(control_model_path),
                    treatment_dir=str(treatment_dir),
                    config=eval_sim_config,
                    episodes=config["eval_episodes"],
                    experiment_id=experiment_id,
                    db_path=db_path,
                )
            except Exception as e:
                print(f"\n  ERROR evaluating {label}: {e}")
                total_rows = 0

            # ── Extract summary metrics ──
            final = training_log[-1] if training_log else {}
            result_entry = {
                "label": label,
                "num_landlords": n_ll,
                "variant": variant,
                "bonus": bonus,
                "info_adv": info_adv,
                "experiment_id": experiment_id,
                "converged": treatment_results["converged"],
                "converge_reason": treatment_results.get("converge_reason", ""),
                "epochs_run": len(training_log),
                "training_time_s": round(t_train, 1),
                "compliance_rate": final.get("compliance_rate", 0.0),
                "mean_price": final.get("mean_price", 0.0),
                "price_cv": final.get("price_cv", 0.0),
                "hub_mean_reward": final.get("hub_mean_reward", 0.0),
                "vacancy_rate": final.get("vacancy_rate", 0.0),
                "hhi": final.get("hhi", 0.0),
                "eval_rows": total_rows,
            }
            manifest["results"].append(result_entry)

            # Save manifest after each config (crash-safe)
            with open(sweep_dir / "manifest.json", "w") as f:
                json.dump(manifest, f, indent=2, default=str)

            print(f"\n  {label}: compliance={result_entry['compliance_rate']:.3f}, "
                  f"price=${result_entry['mean_price']:.0f}, "
                  f"hub_reward={result_entry['hub_mean_reward']:.4f}, "
                  f"time={t_train / 60:.1f}m")

    # ==================================================================
    # Summary table
    # ==================================================================
    total_time = time.perf_counter() - sweep_start
    print()
    print("=" * 60)
    print("SWEEP COMPLETE")
    print("=" * 60)
    print(f"  Total time: {total_time / 3600:.1f} hours")
    print(f"  Results: {sweep_dir}")
    print()

    # Print comparison table
    results = [r for r in manifest["results"] if "error" not in r]
    if results:
        _print_summary_table(results)
        _write_summary_csv(sweep_dir / "summary.csv", results)

    # Final manifest save
    manifest["total_time_s"] = round(total_time, 1)
    with open(sweep_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)


def _print_summary_table(results: list[dict]) -> None:
    """Print a formatted comparison table to stdout."""
    header = (
        f"{'Config':<32} {'N':>3} {'Comply':>7} {'Price':>8} {'Hub Rew':>8} "
        f"{'PriceCV':>8} {'Vacancy':>8} {'Conv':>5} {'Time':>6}"
    )
    print(header)
    print("-" * len(header))

    # Sort by num_landlords then compliance rate descending
    for r in sorted(results, key=lambda x: (x["num_landlords"], -x["compliance_rate"])):
        conv = "Y" if r["converged"] else "N"
        mins = r["training_time_s"] / 60
        print(
            f"{r['label']:<32} {r['num_landlords']:>3} {r['compliance_rate']:>7.3f} "
            f"${r['mean_price']:>7.0f} {r['hub_mean_reward']:>8.4f} "
            f"{r['price_cv']:>8.4f} {r['vacancy_rate']:>8.4f} "
            f"{conv:>5} {mins:>5.1f}m"
        )
    print()


def _write_summary_csv(path: Path, results: list[dict]) -> None:
    """Write results to CSV for easy analysis."""
    import csv

    fields = [
        "label", "num_landlords", "variant", "bonus", "info_adv",
        "compliance_rate", "mean_price", "hub_mean_reward",
        "price_cv", "vacancy_rate", "hhi",
        "converged", "epochs_run", "training_time_s",
        "experiment_id",
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"  Summary CSV: {path}")


if __name__ == "__main__":
    main()
