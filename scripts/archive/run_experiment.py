#!/usr/bin/env python3
"""
CLI wrapper for paired Control vs Treatment evaluation.

Usage:
  uv run python scripts/run_experiment.py \
    --control-model models/sweep_ll_5_control/ippo_model.zip \
    --treatment-dir models/sweep_ll_5_treatment/ \
    --episodes 5 --num-steps 60 --num-landlords 5

  uv run python scripts/run_experiment.py \
    --control-model models/sweep_ll_5_control/ippo_model.zip \
    --treatment-dir models/sweep_ll_5_treatment/ \
    --experiment-id diag_ll_5
"""

import argparse
from pathlib import Path

from src.config import add_simulation_args, sim_config_from_args
from src.evaluation import run_experiment


def main():
    parser = argparse.ArgumentParser(
        description="Run paired Control vs Treatment evaluation episodes"
    )
    parser.add_argument(
        "--control-model", type=str, required=True,
        help="Path to the Control (IPPO) model .zip file",
    )
    parser.add_argument(
        "--treatment-dir", type=str, required=True,
        help="Directory containing hub_model.zip and landlord_model.zip",
    )
    parser.add_argument(
        "--episodes", type=int, default=5,
        help="Number of matched-seed episodes to run (default: 5)",
    )
    parser.add_argument(
        "--experiment-id", type=str, default=None,
        help="Experiment label in the DB (default: auto-generated from num_landlords)",
    )
    parser.add_argument(
        "--db-path", type=Path, default=None,
        help="DuckDB file path (default: data/marl.duckdb)",
    )
    parser.add_argument(
        "--base-seed", type=int, default=1000,
        help="Base seed; episode seeds are base_seed + episode_id (default: 1000)",
    )

    # Shared simulation flags
    add_simulation_args(parser)
    # Override defaults for diagnostic runs
    parser.set_defaults(num_steps=60, lease_term=3)

    args = parser.parse_args()
    config = sim_config_from_args(args)

    # Auto-generate experiment_id if not provided
    experiment_id = args.experiment_id or f"diag_ll_{config.num_landlords}"

    print("=" * 60)
    print("PAIRED EXPERIMENT: Control vs Treatment")
    print("=" * 60)
    print(f"  Experiment ID:  {experiment_id}")
    print(f"  Landlords:      {config.num_landlords}")
    print(f"  Episode length: {config.num_steps} months")
    print(f"  Episodes:       {args.episodes}")
    print(f"  Control model:  {args.control_model}")
    print(f"  Treatment dir:  {args.treatment_dir}")
    expected_rows = args.episodes * config.num_steps * config.num_landlords * 2
    print(f"  Expected rows:  {expected_rows}")

    total = run_experiment(
        control_model_path=args.control_model,
        treatment_dir=args.treatment_dir,
        config=config,
        episodes=args.episodes,
        experiment_id=experiment_id,
        db_path=args.db_path,
        base_seed=args.base_seed,
    )

    print(f"\nExperiment complete. {total} rows written.")


if __name__ == "__main__":
    main()
