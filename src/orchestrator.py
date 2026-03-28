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


def _resolve_rollout_steps(config: dict) -> dict:
    """Convert rollout counts to timesteps if specified.

    If config contains 'landlord_rollouts' or 'hub_rollouts', compute the
    corresponding '*_steps' values from the environment geometry:
      landlord_steps = landlord_rollouts × num_steps × num_landlords × num_envs
      hub_steps      = hub_rollouts      × num_steps × hub_num_envs
    Existing '*_steps' values are overwritten when rollout keys are present.
    """
    config = dict(config)  # shallow copy to avoid mutating caller
    num_steps = config.get("num_steps", 120)
    N = config.get("num_landlords", 5)
    num_envs = config.get("num_envs", 16)
    hub_num_envs = config.get("hub_num_envs", num_envs)

    if "landlord_rollouts" in config:
        config["landlord_steps"] = config["landlord_rollouts"] * num_steps * N * num_envs
    if "hub_rollouts" in config:
        config["hub_steps"] = config["hub_rollouts"] * num_steps * hub_num_envs

    return config


def _train_treatment(
    config: dict,
    sim_config,
    treatment_train_config,
    treatment_dir: Path,
    control_model_path: Path,
    tb_dir: Path | None,
    hub_policy_kwargs: dict | None,
    dashboard=None,
) -> tuple[dict, list[dict]]:
    """Dispatch to the correct treatment training function based on mode.

    Returns (treatment_results, training_log).
    """
    from src.training import train_hub_direct, train_partial_two_level
    from src.training import train_two_level

    N = config["num_landlords"]
    treatment_mode = config.get("treatment_mode", "two_level")

    hub_device = config.get("hub_device", "cpu")

    if treatment_mode == "partial":
        K = config.get("num_adopted", N // 2)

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
            dashboard=dashboard,
        )

        training_log = results.get("training_log", [])

    elif treatment_mode == "direct":
        direct_steps = config["hub_steps"] * config["outer_epochs"]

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
            dashboard=dashboard,
        )

        training_log = []

    else:
        # two_level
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
            warm_start_path=control_model_path,
            tensorboard_dir=tb_dir,
            convergence_window=config["convergence_window"],
            reward_var_threshold=config["reward_var_threshold"],
            compliance_slope_threshold=config["compliance_slope_threshold"],
            price_cv_threshold=config["price_cv_threshold"],
            hub_policy_kwargs=hub_policy_kwargs,
            device=hub_device,
            hub_num_envs=hub_n_envs,
            dashboard=dashboard,
        )

        training_log = results.get("training_log", [])

    return results, training_log


def run_single(config: dict, results_dir: Path, timestamp: str,
               db_path: Path | None = None) -> dict:
    """Run a single experiment configuration: train -> evaluate -> plot.

    Args:
        config: Flat config dict (same format as simulate.py CONFIG).
        results_dir: Directory for all outputs (models, plots, config snapshot).
        timestamp: String used in experiment IDs and directory naming.
        db_path: DuckDB path for eval data. Defaults to results/all_experiments.duckdb.

    Returns:
        Summary dict with training times, eval reward, convergence info, errors.
    """
    from src.dashboard import SimulationDashboard
    from src.training import train_ippo
    from src.evaluation import run_experiment

    config = _resolve_rollout_steps(config)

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

    # Create the single persistent dashboard
    dash = SimulationDashboard(
        num_landlords=N,
        treatment_mode=treatment_mode if hub_enabled else "control_only",
        num_tenants=config.get("num_tenants", 1000),
        num_adopted=config.get("num_adopted") if treatment_mode == "partial" else None,
    )

    with dash:
        # ==============================================================
        # PHASE 1 — Train Control (IPPO)
        # ==============================================================
        t0 = time.perf_counter()

        control_results = train_ippo(
            sim_config=sim_config,
            train_config=control_train_config,
            save_dir=control_dir,
            verbose=0,
            tensorboard_dir=tb_dir,
            num_vec_envs=config["num_envs"],
            zoo_warmstart=config.get("zoo_warmstart", False),
            zoo_finetune_ratio=config.get("zoo_finetune_ratio", 0.2),
            dashboard=dash,
        )

        t1 = time.perf_counter()
        control_time = t1 - t0
        summary["control_training_time_s"] = round(control_time, 1)
        summary["control_eval_reward"] = control_results["total_eval_reward"]
        dash.set_timing(control_time=control_time)

        control_model_path = control_dir / "ippo_model.zip"

        training_log = []

        if hub_enabled:
            # ==========================================================
            # PHASE 2 — Train Treatment
            # ==========================================================
            t2 = time.perf_counter()

            treatment_results, training_log = _train_treatment(
                config=config,
                sim_config=sim_config,
                treatment_train_config=treatment_train_config,
                treatment_dir=treatment_dir,
                control_model_path=control_model_path,
                tb_dir=tb_dir,
                hub_policy_kwargs=hub_policy_kwargs,
                dashboard=dash,
            )

            t3 = time.perf_counter()
            treatment_time = t3 - t2
            summary["treatment_training_time_s"] = round(treatment_time, 1)
            summary["converged"] = treatment_results.get("converged")
            summary["converge_reason"] = treatment_results.get("converge_reason")
            dash.set_timing(treatment_time=treatment_time)

            # Save training metrics plot
            if training_log:
                plot_training_metrics(plots_dir, training_log, N, treatment_mode)

        # ==============================================================
        # PHASE 3 — Evaluate
        # ==============================================================
        dash.set_phase("Evaluating")
        dash.set_status("evaluating")

        eval_sim_config, _, _ = configs_from_dict(config)
        eval_sim_config.num_steps = config.get("eval_steps", 120)

        if db_path is None:
            db_path = _PROJECT_ROOT / "results" / "all_experiments.duckdb"
        experiment_id = f"sim_{N}ll_{timestamp}"

        if hub_enabled:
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
        else:
            total_rows = run_experiment(
                control_model_path=str(control_model_path),
                treatment_dir=str(control_dir),
                config=eval_sim_config,
                episodes=config["eval_episodes"],
                experiment_id=experiment_id,
                db_path=db_path,
                treatment_mode="control_only",
                run_baseline=True,
            )

        # ==============================================================
        # PHASE 4 — Visualize
        # ==============================================================
        dash.set_phase("Generating Plots")

        plot_experiment_price_trajectories(
            plots_dir=plots_dir,
            db_path=db_path,
            experiment_id=experiment_id,
            N=N,
            marginal_cost=config["marginal_cost"],
        )

    # After dashboard stops, it prints a final summary panel.
    # Add file paths to the returned summary.
    summary["total_time_s"] = round(time.perf_counter() - run_t0, 1)
    summary["experiment_id"] = experiment_id

    print(f"  Results: {results_dir}")
    print(f"  Plots:   {plots_dir / 'price_trajectories.png'}")
    if hub_enabled and training_log:
        print(f"           {plots_dir / 'training_metrics.png'}")
    print(f"  Eval DB: {db_path}")
    print(f"  Run ID:  {experiment_id}")

    return summary
