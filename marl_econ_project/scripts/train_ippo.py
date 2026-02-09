#!/usr/bin/env python3
"""
Independent PPO (IPPO) training script for landlord agents.

Thin CLI wrapper around src.training.train_ippo(). Uses SB3 + SuperSuit to
convert the PettingZoo parallel environment into a vectorized environment
suitable for SB3's PPO implementation.

Usage:
  uv run python scripts/train_ippo.py --episodes 500 --save-dir models/ippo_run1
  uv run python scripts/train_ippo.py --episodes 1000 --lr 1e-4 --num-landlords 5
"""

import argparse
from pathlib import Path

from src.config import SimulationConfig
from src.training import TrainingConfig, train_ippo

# Default save location (relative to project root)
_PROJECT_ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="Train IPPO landlord agents on the housing market environment"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
        help="Number of training episodes (default: 500)",
    )
    parser.add_argument(
        "--lr", "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for PPO updates (default: 64)",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=_PROJECT_ROOT / "models" / "ippo_default",
        help="Directory to save trained model (default: models/ippo_default)",
    )
    parser.add_argument(
        "--num-landlords",
        type=int,
        default=5,
        help="Number of landlord agents (default: 5)",
    )
    parser.add_argument(
        "--num-tenants",
        type=int,
        default=1000,
        help="Number of tenants (default: 1000)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=120,
        help="Episode length in months (default: 120)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--tensorboard",
        type=Path,
        default=None,
        metavar="DIR",
        help="Enable TensorBoard logging with economic telemetry to DIR",
    )
    args = parser.parse_args()

    # Build configs from CLI args
    sim_config = SimulationConfig(
        num_landlords=args.num_landlords,
        num_tenants=args.num_tenants,
        num_steps=args.num_steps,
        seed=args.seed,
    )
    train_config = TrainingConfig(
        episodes=args.episodes,
        learning_rate=args.lr,
        batch_size=args.batch_size,
    )

    total_timesteps = args.episodes * sim_config.num_steps * sim_config.num_landlords

    print("=" * 60)
    print("IPPO TRAINING: Housing Market Landlord Agents")
    print("=" * 60)
    print(f"\nConfig:")
    print(f"  Landlords: {sim_config.num_landlords}")
    print(f"  Tenants: {sim_config.num_tenants}")
    print(f"  Episode length: {sim_config.num_steps} months")
    print(f"  Episodes: {train_config.episodes}")
    print(f"  Total timesteps: {total_timesteps:,}")
    print(f"  Learning rate: {train_config.learning_rate}")
    print(f"  Batch size: {train_config.batch_size}")
    print(f"  Save dir: {args.save_dir}")
    if args.tensorboard:
        print(f"  TensorBoard: {args.tensorboard}")
    print()

    # Train
    results = train_ippo(
        sim_config=sim_config,
        train_config=train_config,
        save_dir=args.save_dir,
        verbose=1,
        tensorboard_dir=args.tensorboard,
    )

    print(f"\nModel saved to {results['model_path']}")
    print(f"Training time: {results['training_time_s']:.1f}s")
    print(f"Eval reward: {results['total_eval_reward']:.2f} "
          f"(mean/step: {results['mean_reward_per_step']:.4f})")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
