#!/usr/bin/env python3
"""
Evaluation sweep: load trained models and evaluate across parameter combinations.

Point this at a sweep directory (or single run directory) containing trained
models, configure the eval parameters below, and run:

    uv run python scripts/eval.py

No training happens — just evaluation. Results go to DuckDB + summary CSV.
"""

import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ============================================================================
# CONFIG — Edit this dict, then run the script.
# ============================================================================

CONFIG = {
    # ── Model Source ──
    # Path to a sweep directory or single run directory containing trained models.
    # Sweep dir: auto-discovers all run_*/control/ippo_model.zip
    # Single run: looks for control/ippo_model.zip directly
    "model_dir": "results/sweep_20260312_041113",

    # ── Evaluation Parameters ──
    "eval_episodes": 10,              # episodes per model per config
    "eval_steps": [240],         # episode length in months (sweepable)

    # ── Market Overrides (optional, sweepable) ──
    # These override the training config for eval. Use lists to sweep.
    # Leave as None to use whatever the model was trained with.
    "initial_rent": [500, 1000, 1500, 2000, 3000],  # list to sweep rent levels
    "initial_rent_spread": 0.0,       # 0 = deterministic rent (good for eval); >0 = randomize
    "census_filter": "working_age",   # PUMS filter: "working_age" | "labor_force" | "all"
    "num_tenants": None,
    "price_sensitivity": None,
    "outside_option_quality": None,
    "outside_option_cost": None,
    "incumbency_bonus": None,
    "excess_supply_ratio": None,
    "initial_price_noise": None,
    "logit_temperature": None,
    "brand_pref_weight": None,
    "nested_logit": None,             # None = use training config value
    "nest_dissimilarity": None,       # None = use training config value

    # ── Treatment Evaluation ──
    # Set True to also evaluate treatment models (hub) if they exist.
    # When False, only evaluates control (IPPO) models.
    "eval_treatment": False,
    "treatment_mode": None,           # used when eval_treatment=True
    "num_adopted": None,              # used for partial mode; None = use training config

    # ── Output ──
    "db_name": "eval_sweep.duckdb",   # DuckDB file name (inside output dir)

    # ── Sweep ──
    "sweep": True,
}


# ============================================================================
# Implementation
# ============================================================================

from src.config import SimulationConfig
from src.sweep import build_sweep_grid, make_param_key, write_sweep_summary

# Keys that are eval-specific control flags (not sweepable market parameters)
_EVAL_NON_SWEEPABLE = {"model_dir", "sweep", "eval_treatment", "treatment_mode",
                       "num_adopted", "db_name", "eval_episodes"}


def _build_eval_grid(config: dict) -> tuple[list[str], list[dict]]:
    """Build Cartesian product of sweepable eval parameters.

    Filters the config to only market-override keys, then delegates to
    build_sweep_grid for the Cartesian product logic.

    Returns (swept_keys, list_of_override_dicts).
    """
    # Build a filtered config with only sweepable, non-None keys
    filtered = {k: v for k, v in config.items()
                if k not in _EVAL_NON_SWEEPABLE and v is not None}

    swept_keys, full_configs = build_sweep_grid(filtered)

    if not swept_keys:
        return [], [{}]

    # Extract just the swept override values (not the full config)
    overrides = []
    for cfg in full_configs:
        overrides.append({k: cfg[k] for k in swept_keys})

    return swept_keys, overrides


def _discover_models(model_dir: Path) -> list[dict]:
    """Find all trained models in a sweep or single-run directory.

    Returns list of dicts with keys:
        run_label, run_dir, control_model, treatment_dir, training_config
    """
    models = []

    # Check if this is a single run dir (has control/ directly)
    if (model_dir / "control" / "ippo_model.zip").exists():
        training_config = {}
        config_path = model_dir / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                training_config = json.load(f)
        models.append({
            "run_label": model_dir.name,
            "run_dir": model_dir,
            "control_model": model_dir / "control" / "ippo_model.zip",
            "treatment_dir": model_dir / "treatment" if (model_dir / "treatment").exists() else None,
            "training_config": training_config,
        })
        return models

    # Sweep directory: scan for run_* subdirs
    run_dirs = sorted(model_dir.glob("run_*"))
    for run_dir in run_dirs:
        control_model = run_dir / "control" / "ippo_model.zip"
        if not control_model.exists():
            continue

        training_config = {}
        config_path = run_dir / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                training_config = json.load(f)

        treatment_dir = run_dir / "treatment" if (run_dir / "treatment").exists() else None

        models.append({
            "run_label": run_dir.name,
            "run_dir": run_dir,
            "control_model": control_model,
            "treatment_dir": treatment_dir,
            "training_config": training_config,
        })

    return models


def _build_sim_config(training_config: dict, eval_overrides: dict, config: dict) -> SimulationConfig:
    """Build a SimulationConfig from training config + eval overrides."""
    # Start from training config
    kwargs = {}
    field_names = {f.name for f in SimulationConfig.__dataclass_fields__.values()}

    for key, val in training_config.items():
        if key in field_names:
            kwargs[key] = val

    # Backward compat: old training configs may have initial_rent_range tuple
    if "initial_rent_range" in training_config and "initial_rent_spread" not in training_config:
        lo, hi = training_config["initial_rent_range"]
        center = (lo + hi) / 2.0
        spread = (hi - lo) / (2.0 * center) if center > 0 else 0.0
        kwargs.setdefault("initial_rent", center)
        kwargs["initial_rent_spread"] = spread

    # Apply eval overrides (non-None values from CONFIG)
    for key, val in config.items():
        if key in field_names and val is not None and not isinstance(val, list):
            kwargs[key] = val

    # Apply sweep-specific overrides
    for key, val in eval_overrides.items():
        if key in field_names:
            kwargs[key] = val

    # eval_steps → num_steps
    if "eval_steps" in eval_overrides:
        kwargs["num_steps"] = eval_overrides["eval_steps"]

    return SimulationConfig(**kwargs)


def main() -> None:
    from src.evaluation import run_experiment

    config = CONFIG
    model_dir = Path(config["model_dir"])
    if not model_dir.is_absolute():
        model_dir = _PROJECT_ROOT / model_dir

    # Discover models
    models = _discover_models(model_dir)
    if not models:
        print(f"No trained models found in {model_dir}")
        sys.exit(1)

    # Build eval grid
    swept_keys, eval_configs = _build_eval_grid(config)

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_dir = _PROJECT_ROOT / "results" / f"eval_{timestamp}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    db_path = eval_dir / config.get("db_name", "eval_sweep.duckdb")

    # Save eval config
    with open(eval_dir / "eval_config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    total_runs = len(models) * len(eval_configs)
    eval_treatment = config.get("eval_treatment", False)

    print("=" * 60)
    print(f"EVALUATION SWEEP: {len(models)} models × {len(eval_configs)} configs = {total_runs} runs")
    print("=" * 60)
    print(f"  Model source: {model_dir}")
    print(f"  Models found: {len(models)}")
    if swept_keys:
        for key in swept_keys:
            print(f"  Sweep {key}: {config[key]}")
    print(f"  Episodes per run: {config['eval_episodes']}")
    print(f"  Treatment eval: {eval_treatment}")
    print(f"  Output: {eval_dir}")
    print()

    results = []
    t0 = time.perf_counter()
    run_idx = 0

    try:
        for model_info in models:
            run_label = model_info["run_label"]
            training_config = model_info["training_config"]
            N = training_config.get("num_landlords", 5)

            for eval_override in eval_configs:
                run_idx += 1
                override_str = ", ".join(f"{k}={v}" for k, v in eval_override.items()) if eval_override else "defaults"

                print(f"\n[{run_idx}/{total_runs}] {run_label} ({override_str})")

                sim_config = _build_sim_config(training_config, eval_override, config)

                # Build experiment_id using sweep's param key utility
                param_suffix = make_param_key(swept_keys, eval_override)
                experiment_id = f"{run_label}_{param_suffix}" if param_suffix != "default" else run_label

                treatment_mode = config.get("treatment_mode", "two_level")
                num_adopted = config.get("num_adopted") or training_config.get("num_adopted")

                try:
                    if eval_treatment and model_info["treatment_dir"] is not None:
                        total_rows = run_experiment(
                            control_model_path=str(model_info["control_model"]),
                            treatment_dir=str(model_info["treatment_dir"]),
                            config=sim_config,
                            episodes=config["eval_episodes"],
                            experiment_id=experiment_id,
                            db_path=db_path,
                            treatment_mode=treatment_mode,
                            num_adopted=num_adopted,
                        )
                    else:
                        total_rows = run_experiment(
                            control_model_path=str(model_info["control_model"]),
                            treatment_dir=str(model_info["run_dir"] / "control"),
                            config=sim_config,
                            episodes=config["eval_episodes"],
                            experiment_id=experiment_id,
                            db_path=db_path,
                            treatment_mode="control_only",
                        )

                    result = {
                        "run_label": run_label,
                        "experiment_id": experiment_id,
                        "num_landlords": N,
                        "control_episodes": training_config.get("control_episodes"),
                        "total_rows": total_rows,
                        "error": None,
                    }
                except Exception:
                    tb = traceback.format_exc()
                    print(f"\n  ERROR: {tb.splitlines()[-1]}")
                    result = {
                        "run_label": run_label,
                        "experiment_id": experiment_id,
                        "num_landlords": N,
                        "control_episodes": training_config.get("control_episodes"),
                        "total_rows": 0,
                        "error": tb.splitlines()[-1],
                    }

                for k in swept_keys:
                    result[k] = eval_override.get(k)
                results.append(result)

    except KeyboardInterrupt:
        print(f"\n\nEval sweep interrupted after {run_idx}/{total_runs} runs.")

    # Write summary CSV
    total_time = time.perf_counter() - t0
    eval_metric_cols = ["experiment_id", "num_landlords", "control_episodes", "total_rows", "error"]
    write_sweep_summary(eval_dir, swept_keys, results, metric_cols=eval_metric_cols)

    print()
    print("=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"  Total time: {total_time / 60:.1f} min")
    print(f"  Runs: {len(results)}/{total_runs}")
    print(f"  Results: {eval_dir}")
    print(f"  DB: {db_path}")
    if results:
        print(f"  Summary: {eval_dir / 'summary.csv'}")
    total_rows = sum(r.get("total_rows", 0) for r in results)
    print(f"  Total panel rows: {total_rows:,}")


if __name__ == "__main__":
    main()
