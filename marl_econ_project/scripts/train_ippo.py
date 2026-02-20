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

# Pull defaults from SimulationConfig so CLI stays in sync automatically
_DEFAULTS = SimulationConfig()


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
        default=_DEFAULTS.num_landlords,
        help=f"Number of landlord agents (default: {_DEFAULTS.num_landlords})",
    )
    parser.add_argument(
        "--num-tenants",
        type=int,
        default=_DEFAULTS.num_tenants,
        help=f"Number of tenants (default: {_DEFAULTS.num_tenants})",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=_DEFAULTS.num_steps,
        help=f"Episode length in months (default: {_DEFAULTS.num_steps})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_DEFAULTS.seed,
        help=f"Random seed (default: {_DEFAULTS.seed})",
    )

    # --- Economic parameters ---
    parser.add_argument(
        "--avg-income",
        type=float,
        default=_DEFAULTS.avg_yearly_income,
        help=f"Average yearly tenant income (default: {_DEFAULTS.avg_yearly_income:.0f})",
    )
    parser.add_argument(
        "--initial-rent",
        type=float,
        default=_DEFAULTS.initial_rent,
        help=f"Starting rent for all landlords in $/mo (default: {_DEFAULTS.initial_rent:.0f})",
    )
    parser.add_argument(
        "--marginal-cost",
        type=float,
        default=_DEFAULTS.marginal_cost,
        help=f"Landlord cost per unit per month (default: {_DEFAULTS.marginal_cost:.0f})",
    )
    parser.add_argument(
        "--moving-cost",
        type=float,
        default=_DEFAULTS.moving_cost,
        help=f"Tenant switching cost in dollars (default: {_DEFAULTS.moving_cost:.0f})",
    )
    parser.add_argument(
        "--affordability-ratio",
        type=float,
        default=_DEFAULTS.affordability_ratio,
        help=f"Max rent-to-income ratio (default: {_DEFAULTS.affordability_ratio})",
    )
    parser.add_argument(
        "--logit-temperature",
        type=float,
        default=_DEFAULTS.logit_temperature,
        help=f"Tenant choice randomness; higher = more random (default: {_DEFAULTS.logit_temperature})",
    )
    parser.add_argument(
        "--quality-baseline",
        type=float,
        default=_DEFAULTS.quality_baseline,
        help=f"Base quality for all landlords (default: {_DEFAULTS.quality_baseline})",
    )
    parser.add_argument(
        "--lease-term",
        type=int,
        default=3,
        help="Lease term in months for training (default: 3, shorter = faster feedback)",
    )
    parser.add_argument(
        "--excess-supply",
        type=float,
        default=_DEFAULTS.excess_supply_ratio,
        help=f"Excess supply ratio: total units = tenants * (1 + ratio) (default: {_DEFAULTS.excess_supply_ratio})",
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
        avg_yearly_income=args.avg_income,
        initial_rent=args.initial_rent,
        marginal_cost=args.marginal_cost,
        moving_cost=args.moving_cost,
        affordability_ratio=args.affordability_ratio,
        logit_temperature=args.logit_temperature,
        quality_baseline=args.quality_baseline,
        lease_term_months=args.lease_term,
        excess_supply_ratio=args.excess_supply,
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
    print(f"\nMarket structure:")
    print(f"  Landlords: {sim_config.num_landlords}")
    print(f"  Tenants: {sim_config.num_tenants}")
    print(f"  Excess supply: {sim_config.excess_supply_ratio:.0%} "
          f"({sim_config.units_per_landlord} units/landlord, "
          f"{sim_config.total_units} total)")
    print(f"  Episode length: {sim_config.num_steps} months")
    print(f"\nEconomic parameters:")
    print(f"  Avg yearly income: ${sim_config.avg_yearly_income:,.0f}")
    print(f"  Initial rent: ${sim_config.initial_rent:,.0f}/mo")
    print(f"  Marginal cost: ${sim_config.marginal_cost:,.0f}/mo")
    print(f"  Moving cost: ${sim_config.moving_cost:,.0f}")
    print(f"  Affordability ratio: {sim_config.affordability_ratio}")
    print(f"  Logit temperature: {sim_config.logit_temperature}")
    print(f"  Quality baseline: {sim_config.quality_baseline}")
    print(f"  Lease term: {sim_config.lease_term_months} months")
    print(f"\nTraining:")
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
