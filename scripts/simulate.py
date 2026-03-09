#!/usr/bin/env python3
"""
Unified orchestrator: train Control, train Treatment, evaluate, and visualize.

Edit the CONFIG dict below, then run:
    uv run python scripts/simulate.py

No CLI flags needed. Everything is controlled from CONFIG.
"""

import json
import sys
import time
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
    "num_landlords": 20,
    "num_tenants": 2000,
    "num_steps": 120,
    "seed": 42,

    # ── Economics ──
    
    "price_floor": 500.0,
    "price_ceiling": 5000.0,
    "initial_rent": 700.0,
    "marginal_cost": 350.0,
    "avg_yearly_income": 65_000.0,
    "moving_cost": 1500.0,
    "affordability_ratio": 0.50,
    "lease_term_months": 6,
    "excess_supply_ratio": 0.20,
    "initial_price_noise": 0.30,    # ±30% around initial_rent on reset
    "price_sensitivity": 0.05,
    "outside_option_quality": -2.0,
    "outside_option_cost": 800.0,
    "incumbency_bonus": 0.3,
    "soft_affordability_threshold": 0.30,
    "burden_steepness": 50.0,
    "brand_pref_weight": 0.5,
    "logit_temperature": 1.0,
    "quality_baseline": 5.0,

    # ── Hub ──
    "hub_reward_variant": "linear",
    "hub_reward_alpha": 2.0,
    "hub_compliance_threshold": 0.5,
    "hub_compliance_beta": 0.5,
    "landlord_compliance_bonus": 0.10,  # Small reward for following hub rec

    # ── Treatment Mode ──
    # "two_level": hub recommends, landlords decide (original MARL)
    # "direct":    hub sets all prices directly (RealPage model)
    # "partial":   hub controls K landlords, rest use frozen IPPO
    "treatment_mode": "partial",
    "num_adopted": 10,  # K: number of hub-controlled landlords (partial mode)

    # ── Control Training ──
    "control_episodes": 1000,
    "control_lr": 3e-4,
    "control_batch_size": 1920,  # n_steps(120) × num_envs(16) = 1 full batch

    # ── Treatment Training ──
    "outer_epochs": 1,
    "landlord_steps": 50_000,
    "hub_steps": 750_000,
    "treatment_lr": 3e-4,
    "hub_lr": 3e-4,
    "treatment_batch_size": 1920,  # n_steps(120) × num_envs(16) = 1 full batch

    # ── Convergence ──
    "convergence_window": 8,
    "reward_var_threshold": 0.01,
    "compliance_slope_threshold": 0.001,
    "price_cv_threshold": 0.02,

    # ── Hub Architecture ──
    "hub_arch": "attention",  # "mlp" or "attention"
    "hub_embed_dim": 32,
    "hub_num_heads": 2,

    # ── Shared ──
    "num_envs": 16,

    # ── Evaluation ──
    "eval_episodes": 5,
    "eval_steps": 120,

    # ── Output ──
    "tensorboard": True,
}


# ============================================================================
# Implementation — no need to edit below this line
# ============================================================================

def _build_configs(config: dict):
    """Build SimulationConfig, TrainingConfig, and extras from CONFIG dict."""
    from src.config import SimulationConfig
    from src.training import TrainingConfig

    sim_config = SimulationConfig(
        num_landlords=config["num_landlords"],
        num_tenants=config["num_tenants"],
        num_steps=config["num_steps"],
        seed=config["seed"],
        price_floor=config["price_floor"],
        price_ceiling=config["price_ceiling"],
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
    )

    control_train_config = TrainingConfig(
        episodes=config["control_episodes"],
        learning_rate=config["control_lr"],
        batch_size=config["control_batch_size"],
    )

    # Landlord episodes for treatment: steps / (num_steps * num_landlords)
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


def _plot_training_metrics(plots_dir: Path, training_log: list[dict], N: int,
                           treatment_mode: str = "two_level") -> None:
    """Generate training_metrics.png from the training log."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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


def _plot_price_trajectories(plots_dir: Path, db_path: Path,
                              experiment_id: str, N: int, marginal_cost: float) -> None:
    """Generate price_trajectories.png from eval duckdb data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import duckdb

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


def main() -> None:
    from src.training import (
        train_ippo, train_hub_direct,
        train_partial_two_level,
    )
    from scripts.train_two_level import train_two_level
    from scripts.run_experiment import run_experiment

    config = CONFIG
    N = config["num_landlords"]
    treatment_mode = config.get("treatment_mode", "two_level")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = _PROJECT_ROOT / "results" / f"sim_{N}ll_{timestamp}"
    control_dir = results_dir / "control"
    treatment_dir = results_dir / "treatment"
    plots_dir = results_dir / "plots"

    for d in [control_dir, treatment_dir, plots_dir]:
        d.mkdir(parents=True, exist_ok=True)

    sim_config, control_train_config, treatment_train_config = _build_configs(config)

    # Save config snapshot
    with open(results_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    tb_dir = results_dir / "tensorboard" if config["tensorboard"] else None

    # Build hub policy kwargs from config
    if config["hub_arch"] == "attention":
        from src.agents.hub_attention import HubAttentionExtractor
        hub_policy_kwargs = dict(
            features_extractor_class=HubAttentionExtractor,
            features_extractor_kwargs={
                "num_landlords": N,
                "embed_dim": config["hub_embed_dim"],
                "num_heads": config["hub_num_heads"],
            },
            net_arch=[64, 64],
        )
    else:
        hub_policy_kwargs = None

    print("=" * 60)
    print(f"SIMULATE: N={N} landlords, mode={treatment_mode}")
    print("=" * 60)
    print(f"  Results dir: {results_dir}")
    print()

    # ==================================================================
    # PHASE 1 — Train Control (IPPO)
    # ==================================================================
    print("=" * 60)
    print("PHASE 1: Train Control (IPPO)")
    print("=" * 60)
    t0 = time.perf_counter()

    control_results = train_ippo(
        sim_config=sim_config,
        train_config=control_train_config,
        save_dir=control_dir,
        verbose=1,
        tensorboard_dir=tb_dir,
        num_vec_envs=config["num_envs"],
    )

    t1 = time.perf_counter()
    print(f"\n  Control training: {t1 - t0:.1f}s")
    print(f"  Eval reward: {control_results['total_eval_reward']:.4f}")
    print(f"  Model saved: {control_results['model_path']}")

    control_model_path = control_dir / "ippo_model.zip"

    # ==================================================================
    # PHASE 2 — Train Treatment
    # ==================================================================
    print()
    print("=" * 60)

    training_log = []

    if treatment_mode == "partial":
        # Partial adoption with alternating optimization:
        # Hub controls K landlords, N-K use IPPO that adapts each epoch
        K = config.get("num_adopted", N // 2)
        print(f"PHASE 2: Train Treatment (Partial Adoption: {K}/{N}, "
              f"{config['outer_epochs']} epochs)")
        print("=" * 60)

        treatment_results = train_partial_two_level(
            sim_config=sim_config,
            control_model_path=str(control_model_path),
            num_adopted=K,
            save_dir=treatment_dir,
            outer_epochs=config["outer_epochs"],
            ippo_steps=config["landlord_steps"],
            hub_steps=config["hub_steps"],
            ippo_lr=config["treatment_lr"],
            hub_lr=config["hub_lr"],
            batch_size=config["treatment_batch_size"],
            num_envs=config["num_envs"],
            tensorboard_dir=tb_dir,
            hub_policy_kwargs=hub_policy_kwargs,
            convergence_window=config["convergence_window"],
            reward_var_threshold=config["reward_var_threshold"],
            price_cv_threshold=config["price_cv_threshold"],
            verbose=1,
        )

        training_log = treatment_results.get("training_log", [])
        print(f"\n  Converged: {treatment_results['converged']}")
        if treatment_results.get("converge_reason"):
            print(f"  Reason: {treatment_results['converge_reason']}")

    elif treatment_mode == "direct":
        # Direct pricing: hub sets all prices, no landlord policies
        print("PHASE 2: Train Treatment (Direct Hub Pricing)")
        print("=" * 60)

        direct_steps = config["hub_steps"] * config["outer_epochs"]
        print(f"  Total timesteps: {direct_steps:,}")

        treatment_results = train_hub_direct(
            sim_config=sim_config,
            total_timesteps=direct_steps,
            learning_rate=config["hub_lr"],
            batch_size=config["treatment_batch_size"],
            save_dir=treatment_dir,
            verbose=1,
            tensorboard_dir=tb_dir,
            num_vec_envs=config["num_envs"],
            hub_policy_kwargs=hub_policy_kwargs,
        )

        print(f"\n  Training time: {treatment_results['training_time_s']:.1f}s")
        print(f"  Eval reward: {treatment_results['mean_eval_reward']:.4f}")
        print(f"  Eval mean price: ${treatment_results['eval_mean_price']:.2f}")

    else:
        # Two-level: hub recommends, landlords decide
        print("PHASE 2: Train Treatment (Two-Level)")
        print("=" * 60)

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
            warm_start_path=None,
            tensorboard_dir=tb_dir,
            convergence_window=config["convergence_window"],
            reward_var_threshold=config["reward_var_threshold"],
            compliance_slope_threshold=config["compliance_slope_threshold"],
            price_cv_threshold=config["price_cv_threshold"],
            hub_policy_kwargs=hub_policy_kwargs,
        )

        training_log = treatment_results.get("training_log", [])
        print(f"\n  Converged: {treatment_results['converged']}")
        if treatment_results.get("converge_reason"):
            print(f"  Reason: {treatment_results['converge_reason']}")

    # Save training metrics plot (for modes with epoch data)
    if training_log:
        _plot_training_metrics(plots_dir, training_log, N, treatment_mode)
        print(f"  Training metrics saved to {plots_dir / 'training_metrics.png'}")

    # ==================================================================
    # PHASE 3 — Evaluate (paired control vs treatment)
    # ==================================================================
    print()
    print("=" * 60)
    print("PHASE 3: Paired Evaluation")
    print("=" * 60)

    # Build eval config with shorter episode length
    eval_sim_config, _, _ = _build_configs(config)
    eval_sim_config.num_steps = config["eval_steps"]

    # Shared DB across all runs; unique experiment_id per run
    db_path = _PROJECT_ROOT / "results" / "experiments.duckdb"
    experiment_id = f"sim_{N}ll_{timestamp}"

    total_rows = run_experiment(
        control_model_path=str(control_model_path),
        treatment_dir=str(treatment_dir),
        config=eval_sim_config,
        episodes=config["eval_episodes"],
        experiment_id=experiment_id,
        db_path=db_path,
        treatment_mode=treatment_mode,
        num_adopted=config.get("num_adopted"),
    )
    print(f"\n  {total_rows} panel rows written to {db_path}")

    # ==================================================================
    # PHASE 4 — Visualize
    # ==================================================================
    print()
    print("=" * 60)
    print("PHASE 4: Price Trajectories")
    print("=" * 60)

    _plot_price_trajectories(
        plots_dir=plots_dir,
        db_path=db_path,
        experiment_id=experiment_id,
        N=N,
        marginal_cost=config["marginal_cost"],
    )
    print(f"  Figures saved to {plots_dir}/")

    # ==================================================================
    # Summary
    # ==================================================================
    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"  Results: {results_dir}")
    print(f"  Plots:   {plots_dir / 'price_trajectories.png'}")
    print(f"           {plots_dir / 'training_metrics.png'}")
    print(f"  Eval DB: {db_path}")
    print(f"  Run ID:  {experiment_id}")


if __name__ == "__main__":
    main()
