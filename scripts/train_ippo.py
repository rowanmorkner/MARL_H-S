#!/usr/bin/env python3
"""
Independent PPO (IPPO) training script for landlord agents.

Thin CLI wrapper around src.training.train_ippo(). Uses SB3 + SuperSuit to
convert the PettingZoo parallel environment into a vectorized environment
suitable for SB3's PPO implementation.

Usage:
  uv run python scripts/train_ippo.py                          # saves to models/ippo_1, then ippo_2, ...
  uv run python scripts/train_ippo.py --save-dir models/custom # explicit save directory
  uv run python scripts/train_ippo.py --episodes 1000 --lr 1e-4 --num-landlords 5
"""

import argparse
import re
from pathlib import Path

from src.config import add_simulation_args, sim_config_from_args
from src.training import TrainingConfig, train_ippo

_PROJECT_ROOT = Path(__file__).parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"


def _next_save_dir() -> Path:
    """Find the next sequential save directory (models/ippo_1, ippo_2, ...).

    Scans existing ippo_N directories under models/ and returns ippo_{max+1}.
    """
    max_index = 0
    if _MODELS_DIR.exists():
        for entry in _MODELS_DIR.iterdir():
            match = re.fullmatch(r"ippo_(\d+)", entry.name)
            if match:
                max_index = max(max_index, int(match.group(1)))
    return _MODELS_DIR / f"ippo_{max_index + 1}"


def main():
    parser = argparse.ArgumentParser(
        description="Train IPPO landlord agents on the housing market environment"
    )

    # --- Training-specific flags ---
    parser.add_argument(
        "--episodes", type=int, default=500,
        help="Number of training episodes (default: 500)",
    )
    parser.add_argument(
        "--lr", "--learning-rate", type=float, default=3e-4,
        help="Learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Mini-batch size for PPO updates (default: 64)",
    )
    parser.add_argument(
        "--save-dir", type=Path,
        default=None,
        help="Directory to save trained model (default: models/ippo_N, auto-incremented)",
    )
    parser.add_argument(
        "--tensorboard", type=Path, default=None, metavar="DIR",
        help="Enable TensorBoard logging with economic telemetry to DIR",
    )
    parser.add_argument(
        "--num-envs", type=int, default=1,
        help="Number of parallel env copies for rollout collection (default: 1)",
    )

    # --- Shared simulation flags (from config.py) ---
    add_simulation_args(parser)
    # Override lease-term default: shorter leases = faster RL feedback
    parser.set_defaults(lease_term=3)

    args = parser.parse_args()

    # Resolve auto-incremented save directory if not explicitly provided
    if args.save_dir is None:
        args.save_dir = _next_save_dir()

    # Build configs from CLI args
    sim_config = sim_config_from_args(args)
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
    print(f"  Parallel envs: {args.num_envs}")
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
        num_vec_envs=args.num_envs,
    )

    print(f"\nModel saved to {results['model_path']}")
    print(f"Training time: {results['training_time_s']:.1f}s")
    print(f"Eval reward: {results['total_eval_reward']:.2f} "
          f"(mean/step: {results['mean_reward_per_step']:.4f})")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
