"""
Experiment orchestrator: train IPPO, evaluate, and visualize.

Provides ``run_single()`` — the core pipeline that can be called from any
script (simulate.py, sweep jobs, notebooks, etc.).
"""

import json
import time
from pathlib import Path

from src.analysis.plots import plot_experiment_price_trajectories
from src.config import configs_from_dict
from src.db import get_db, init_schema, insert_run_config


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_single(config: dict, results_dir: Path, timestamp: str,
               db_path: Path | None = None,
               sweep_index: int = 0, sweep_total: int = 0,
               sweep_label: str = "", sweep_start: float | None = None) -> dict:
    """Run a single experiment configuration: train -> evaluate -> plot.

    Args:
        config: Flat config dict (same format as simulate.py CONFIG).
        results_dir: Directory for all outputs (models, plots, config snapshot).
        timestamp: String used in experiment IDs and directory naming.
        db_path: DuckDB path for eval data. Defaults to results/all_experiments.duckdb.
        sweep_index: Current sweep position (0-based).
        sweep_total: Total number of sweep configs (0 = not a sweep).
        sweep_label: Run label string for display.
        sweep_start: perf_counter timestamp of sweep start (for ETA).

    Returns:
        Summary dict with training times, eval reward, errors.
    """
    from src.dashboard import SimulationDashboard
    from src.training import train_ippo
    from src.evaluation import run_experiment

    summary = {
        "eval_reward": None,
        "training_time_s": None,
        "total_time_s": None,
        "policy_mode": None,
        "error": None,
    }
    run_t0 = time.perf_counter()

    N = config["num_landlords"]
    policy_mode = config.get("policy_mode", "shared")
    summary["policy_mode"] = policy_mode

    model_dir = results_dir / f"ippo_{policy_mode}"
    plots_dir = results_dir / "plots"

    for d in [model_dir, plots_dir]:
        d.mkdir(parents=True, exist_ok=True)

    sim_config, train_config = configs_from_dict(config)

    # Save config snapshot
    with open(results_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    tb_dir = results_dir / "tensorboard" if config.get("tensorboard") else None

    # Create the single persistent dashboard
    dash = SimulationDashboard(
        num_landlords=N,
        num_tenants=config.get("num_tenants", 1000),
        sweep_index=sweep_index,
        sweep_total=sweep_total,
        sweep_label=sweep_label,
    )
    if sweep_start is not None:
        dash._sweep_start = sweep_start

    with dash:
        # ==============================================================
        # PHASE 1 — Train IPPO (shared or independent)
        # ==============================================================
        t0 = time.perf_counter()

        train_results = train_ippo(
            sim_config=sim_config,
            train_config=train_config,
            save_dir=model_dir,
            verbose=0,
            tensorboard_dir=tb_dir,
            num_vec_envs=config["num_envs"],
            zoo_warmstart=config.get("zoo_warmstart", False),
            zoo_finetune_ratio=config.get("zoo_finetune_ratio", 0.2),
            dashboard=dash,
        )

        t1 = time.perf_counter()
        train_time = t1 - t0
        summary["training_time_s"] = round(train_time, 1)
        summary["eval_reward"] = train_results["total_eval_reward"]
        dash.set_timing(control_time=train_time)

        # ==============================================================
        # PHASE 2 — Evaluate
        # ==============================================================
        dash.set_phase("Evaluating")
        dash.set_status("evaluating")

        eval_sim_config, _ = configs_from_dict(config)
        # eval_steps is a legacy override; when absent, eval uses num_steps.
        if "eval_steps" in config:
            eval_sim_config.num_steps = config["eval_steps"]

        if db_path is None:
            db_path = _PROJECT_ROOT / "results" / "experiments.duckdb"
        experiment_id = f"sim_{N}ll_{policy_mode}_{timestamp}"

        # Write run config to DB for R analysis joins
        config_conn = get_db(db_path)
        init_schema(config_conn)
        insert_run_config(config_conn, experiment_id, eval_sim_config)
        config_conn.close()

        # eval loads whichever save format model_dir contains
        total_rows = run_experiment(
            model_path=str(model_dir),
            config=eval_sim_config,
            policy_mode=policy_mode,
            episodes=config["eval_episodes"],
            experiment_id=experiment_id,
            db_path=db_path,
            run_rule_baseline=True,
        )

        # ==============================================================
        # PHASE 3 — Visualize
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
    summary["total_time_s"] = round(time.perf_counter() - run_t0, 1)
    summary["experiment_id"] = experiment_id

    print(f"  Results: {results_dir}")
    print(f"  Plots:   {plots_dir / 'price_trajectories.png'}")
    print(f"  Eval DB: {db_path}")
    print(f"  Run ID:  {experiment_id}")

    return summary
