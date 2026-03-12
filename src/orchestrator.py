"""
Experiment orchestrator: train Control, train Treatment, evaluate, and visualize.

Provides ``run_single()`` — the core pipeline that can be called from any
script (simulate.py, sweep jobs, notebooks, etc.).
"""

import json
import time
from pathlib import Path

from src.analysis.plots import plot_experiment_price_trajectories, plot_training_metrics
from src.config import configs_from_dict


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _train_treatment(
    config: dict,
    sim_config,
    treatment_train_config,
    treatment_dir: Path,
    control_model_path: Path,
    tb_dir: Path | None,
    hub_policy_kwargs: dict | None,
) -> tuple[dict, list[dict]]:
    """Dispatch to the correct treatment training function based on mode.

    Returns (treatment_results, training_log).
    """
    from src.training import train_hub_direct, train_partial_two_level
    from scripts.train_two_level import train_two_level

    N = config["num_landlords"]
    treatment_mode = config.get("treatment_mode", "two_level")

    hub_device = config.get("hub_device", "cpu")

    if treatment_mode == "partial":
        K = config.get("num_adopted", N // 2)
        print(f"PHASE 2: Train Treatment (Partial Adoption: {K}/{N}, "
              f"{config['outer_epochs']} epochs)")
        print("=" * 60)

        hub_n_envs = config.get("hub_num_envs", config["num_envs"])
        results = train_partial_two_level(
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
            hub_num_envs=hub_n_envs,
            tensorboard_dir=tb_dir,
            hub_policy_kwargs=hub_policy_kwargs,
            convergence_window=config["convergence_window"],
            reward_var_threshold=config["reward_var_threshold"],
            price_cv_threshold=config["price_cv_threshold"],
            verbose=1,
            device=hub_device,
        )

        training_log = results.get("training_log", [])
        print(f"\n  Converged: {results['converged']}")
        if results.get("converge_reason"):
            print(f"  Reason: {results['converge_reason']}")

    elif treatment_mode == "direct":
        print("PHASE 2: Train Treatment (Direct Hub Pricing)")
        print("=" * 60)

        direct_steps = config["hub_steps"] * config["outer_epochs"]
        print(f"  Total timesteps: {direct_steps:,}")

        hub_n_envs = config.get("hub_num_envs", config["num_envs"])
        results = train_hub_direct(
            sim_config=sim_config,
            total_timesteps=direct_steps,
            learning_rate=config["hub_lr"],
            batch_size=config["treatment_batch_size"],
            save_dir=treatment_dir,
            verbose=1,
            tensorboard_dir=tb_dir,
            num_vec_envs=hub_n_envs,
            hub_policy_kwargs=hub_policy_kwargs,
            device=hub_device,
        )

        training_log = []
        print(f"\n  Training time: {results['training_time_s']:.1f}s")
        print(f"  Eval reward: {results['mean_eval_reward']:.4f}")
        print(f"  Eval mean price: ${results['eval_mean_price']:.2f}")

    else:
        # two_level
        print("PHASE 2: Train Treatment (Two-Level)")
        print("=" * 60)

        hub_n_envs = config.get("hub_num_envs", config["num_envs"])
        results = train_two_level(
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
            device=hub_device,
            hub_num_envs=hub_n_envs,
        )

        training_log = results.get("training_log", [])
        print(f"\n  Converged: {results['converged']}")
        if results.get("converge_reason"):
            print(f"  Reason: {results['converge_reason']}")

    return results, training_log


def run_single(config: dict, results_dir: Path, timestamp: str,
               db_path: Path | None = None) -> dict:
    """Run a single experiment configuration: train → evaluate → plot.

    Args:
        config: Flat config dict (same format as simulate.py CONFIG).
        results_dir: Directory for all outputs (models, plots, config snapshot).
        timestamp: String used in experiment IDs and directory naming.
        db_path: DuckDB path for eval data. Defaults to results/all_experiments.duckdb.

    Returns:
        Summary dict with training times, eval reward, convergence info, errors.
    """
    from src.training import train_ippo
    from scripts.run_experiment import run_experiment

    summary = {
        "control_eval_reward": None,
        "control_training_time_s": None,
        "treatment_training_time_s": None,
        "converged": None,
        "converge_reason": None,
        "total_time_s": None,
        "error": None,
    }
    run_t0 = time.perf_counter()

    N = config["num_landlords"]
    hub_enabled = config.get("hub", True)
    treatment_mode = config.get("treatment_mode", "two_level")

    control_dir = results_dir / "control"
    treatment_dir = results_dir / "treatment"
    plots_dir = results_dir / "plots"

    dirs_to_create = [control_dir, plots_dir]
    if hub_enabled:
        dirs_to_create.append(treatment_dir)
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)

    sim_config, control_train_config, treatment_train_config = configs_from_dict(config)

    # Save config snapshot
    with open(results_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    tb_dir = results_dir / "tensorboard" if config.get("tensorboard") else None

    # Build hub policy kwargs
    hub_policy_kwargs = None
    if hub_enabled and config.get("hub_arch") == "attention":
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

    print("=" * 60)
    if hub_enabled:
        print(f"SIMULATE: N={N} landlords, mode={treatment_mode}")
    else:
        print(f"SIMULATE: N={N} landlords, control only (no hub)")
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
        zoo_warmstart=config.get("zoo_warmstart", False),
        zoo_finetune_ratio=config.get("zoo_finetune_ratio", 0.2),
    )

    t1 = time.perf_counter()
    summary["control_training_time_s"] = round(t1 - t0, 1)
    summary["control_eval_reward"] = control_results["total_eval_reward"]
    print(f"\n  Control training: {t1 - t0:.1f}s")
    print(f"  Eval reward: {control_results['total_eval_reward']:.4f}")
    print(f"  Model saved: {control_results['model_path']}")

    control_model_path = control_dir / "ippo_model.zip"

    training_log = []

    if hub_enabled:
        # ==============================================================
        # PHASE 2 — Train Treatment
        # ==============================================================
        print()
        print("=" * 60)
        t2 = time.perf_counter()

        treatment_results, training_log = _train_treatment(
            config=config,
            sim_config=sim_config,
            treatment_train_config=treatment_train_config,
            treatment_dir=treatment_dir,
            control_model_path=control_model_path,
            tb_dir=tb_dir,
            hub_policy_kwargs=hub_policy_kwargs,
        )

        t3 = time.perf_counter()
        summary["treatment_training_time_s"] = round(t3 - t2, 1)
        summary["converged"] = treatment_results.get("converged")
        summary["converge_reason"] = treatment_results.get("converge_reason")

        # Save training metrics plot
        if training_log:
            plot_training_metrics(plots_dir, training_log, N, treatment_mode)
            print(f"  Training metrics saved to {plots_dir / 'training_metrics.png'}")

    # ==================================================================
    # PHASE 3 — Evaluate
    # ==================================================================
    print()
    print("=" * 60)

    eval_sim_config, _, _ = configs_from_dict(config)
    eval_sim_config.num_steps = config.get("eval_steps", 120)

    if db_path is None:
        db_path = _PROJECT_ROOT / "results" / "all_experiments.duckdb"
    experiment_id = f"sim_{N}ll_{timestamp}"

    if hub_enabled:
        print("PHASE 3: Paired Evaluation")
        print("=" * 60)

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
    else:
        print("PHASE 2: Control-Only Evaluation")
        print("=" * 60)

        total_rows = run_experiment(
            control_model_path=str(control_model_path),
            treatment_dir=str(control_dir),  # dummy; not used in control-only
            config=eval_sim_config,
            episodes=config["eval_episodes"],
            experiment_id=experiment_id,
            db_path=db_path,
            treatment_mode="control_only",
        )
        print(f"\n  {total_rows} panel rows written to {db_path}")

    # ==================================================================
    # PHASE 4 — Visualize
    # ==================================================================
    print()
    print("=" * 60)
    print(f"PHASE {'4' if hub_enabled else '3'}: Price Trajectories")
    print("=" * 60)

    plot_experiment_price_trajectories(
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
    summary["total_time_s"] = round(time.perf_counter() - run_t0, 1)
    summary["experiment_id"] = experiment_id
    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"  Results: {results_dir}")
    print(f"  Plots:   {plots_dir / 'price_trajectories.png'}")
    if hub_enabled and training_log:
        print(f"           {plots_dir / 'training_metrics.png'}")
    print(f"  Eval DB: {db_path}")
    print(f"  Run ID:  {experiment_id}")

    return summary
