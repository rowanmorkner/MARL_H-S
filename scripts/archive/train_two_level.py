#!/usr/bin/env python3
"""
CLI wrapper for two-level alternating optimization training.

Implements the Zheng et al. (2022) style alternating training loop that
co-trains a Hub policy and landlord IPPO policies:

  For each outer epoch:
    1. Freeze Hub -> train landlords (IPPO) against frozen Hub
    2. Freeze landlords -> train Hub (PPO) against frozen landlords
    3. Log metrics, save checkpoints, check convergence

Usage:
  uv run python scripts/train_two_level.py
  uv run python scripts/train_two_level.py --outer-epochs 15 --landlord-steps 100000 --hub-steps 100000
  uv run python scripts/train_two_level.py --save-dir models/two_level_1 --tensorboard runs/two_level
"""

import argparse
from pathlib import Path

from src.config import add_simulation_args, sim_config_from_args
from src.training import TrainingConfig, train_two_level
from src.utils import next_sequential_dir

_PROJECT_ROOT = Path(__file__).parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"


def main():
    parser = argparse.ArgumentParser(
        description="Two-level alternating optimization: Hub + landlord IPPO"
    )

    # --- Training-specific flags ---
    parser.add_argument(
        "--outer-epochs", type=int, default=15,
        help="Number of outer alternating epochs (default: 15)",
    )
    parser.add_argument(
        "--landlord-steps", type=int, default=100_000,
        help="Timesteps per landlord IPPO training phase (default: 100000)",
    )
    parser.add_argument(
        "--hub-steps", type=int, default=100_000,
        help="Timesteps per Hub PPO training phase (default: 100000)",
    )
    parser.add_argument(
        "--lr", "--learning-rate", type=float, default=3e-4,
        help="Landlord IPPO learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--hub-lr", type=float, default=3e-4,
        help="Hub PPO learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2048,
        help="Mini-batch size for PPO updates (default: 2048)",
    )
    parser.add_argument(
        "--num-envs", type=int, default=4,
        help="Number of parallel env copies for landlord and hub rollouts (default: 4)",
    )
    parser.add_argument(
        "--save-dir", type=Path, default=None,
        help="Directory to save models + logs (default: models/two_level_N)",
    )
    parser.add_argument(
        "--tensorboard", type=Path, default=None, metavar="DIR",
        help="Enable TensorBoard logging to DIR",
    )

    # --- Warm-start from control model ---
    parser.add_argument(
        "--warm-start", type=Path, default=None, metavar="MODEL_PATH",
        help="Path to pre-trained control IPPO model (.zip) for warm-starting treatment landlords",
    )

    # --- Convergence tuning ---
    parser.add_argument(
        "--convergence-window", type=int, default=5,
        help="Number of outer epochs for convergence checks (default: 5)",
    )
    parser.add_argument(
        "--reward-var-threshold", type=float, default=0.01,
        help="Landlord reward variance threshold for convergence (default: 0.01)",
    )
    parser.add_argument(
        "--compliance-slope-threshold", type=float, default=0.005,
        help="Compliance rate slope threshold for convergence (default: 0.005)",
    )
    parser.add_argument(
        "--price-cv-threshold", type=float, default=0.02,
        help="Price coefficient of variation threshold for convergence (default: 0.02)",
    )

    # --- Shared simulation flags (from config.py) ---
    add_simulation_args(parser)
    # Override lease-term default: shorter leases = faster RL feedback
    parser.set_defaults(lease_term=3)

    args = parser.parse_args()

    # Resolve save directory
    if args.save_dir is None:
        args.save_dir = next_sequential_dir(_MODELS_DIR, "two_level")

    # Build simulation config from CLI args
    sim_config = sim_config_from_args(args)

    # Landlord training config: convert total timesteps to episodes
    landlord_episodes = max(
        1,
        args.landlord_steps // (sim_config.num_steps * sim_config.num_landlords),
    )
    train_config = TrainingConfig(
        episodes=landlord_episodes,
        learning_rate=args.lr,
        batch_size=args.batch_size,
    )

    result = train_two_level(
        sim_config=sim_config,
        train_config=train_config,
        save_dir=args.save_dir,
        outer_epochs=args.outer_epochs,
        landlord_steps=args.landlord_steps,
        hub_steps=args.hub_steps,
        hub_lr=args.hub_lr,
        batch_size=args.batch_size,
        num_envs=args.num_envs,
        warm_start_path=args.warm_start,
        tensorboard_dir=args.tensorboard,
        convergence_window=args.convergence_window,
        reward_var_threshold=args.reward_var_threshold,
        compliance_slope_threshold=args.compliance_slope_threshold,
        price_cv_threshold=args.price_cv_threshold,
    )


if __name__ == "__main__":
    main()
