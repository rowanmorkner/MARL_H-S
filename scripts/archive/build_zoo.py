#!/usr/bin/env python3
"""
Build the pretrained model zoo at standard N values.

Trains IPPO (control) models at several market sizes and saves them to
models/zoo/ for warm-starting future runs.

Usage:
    uv run python scripts/build_zoo.py
    uv run python scripts/build_zoo.py --n-values 5 10 20
    uv run python scripts/build_zoo.py --ippo-steps 500000
"""

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import SimulationConfig
from src.model_zoo import save_to_zoo, print_zoo


def _build_sim_config(n: int) -> SimulationConfig:
    """Create a SimulationConfig scaled to N landlords."""
    return SimulationConfig(
        num_landlords=n,
        num_tenants=n * 100,  # 100 tenants per landlord
        num_steps=120,
        seed=42,
        initial_rent=700.0,
        marginal_cost=350.0,
        price_floor=500.0,
        price_ceiling=5000.0,
        initial_price_noise=0.30,
        lease_term_months=6,
        excess_supply_ratio=0.20,
    )


def build_ippo_zoo(
    n_values: list[int],
    ippo_steps: int = 300_000,
    num_envs: int = 8,
    zoo_dir: Path | None = None,
) -> None:
    """Train and save IPPO models at each N value."""
    from src.training import train_ippo, TrainingConfig

    for n in n_values:
        print(f"\n{'='*60}")
        print(f"BUILDING IPPO: N={n}")
        print(f"{'='*60}")

        config = _build_sim_config(n)
        episodes = max(1, ippo_steps // (config.num_steps * n))
        tc = TrainingConfig(episodes=episodes, batch_size=min(1920, config.num_steps * n * num_envs))

        t0 = time.perf_counter()
        result = train_ippo(
            sim_config=config,
            train_config=tc,
            save_dir=None,  # Don't save to a separate dir
            verbose=1,
            num_vec_envs=num_envs,
        )
        elapsed = time.perf_counter() - t0

        # Save to zoo
        path = save_to_zoo(
            model=result["landlord_model"],
            model_type="ippo",
            num_landlords=n,
            eval_reward=result["total_eval_reward"],
            training_steps=result["total_timesteps"],
            zoo_dir=zoo_dir,
        )
        print(f"  Saved to {path} ({elapsed:.1f}s, reward={result['total_eval_reward']:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Build pretrained model zoo")
    parser.add_argument(
        "--n-values", type=int, nargs="+", default=[5, 10, 15, 20],
        help="Number of landlords to train IPPO models for (default: 5 10 15 20)",
    )
    parser.add_argument(
        "--ippo-steps", type=int, default=300_000,
        help="Total IPPO training timesteps per N (default: 300000)",
    )
    parser.add_argument(
        "--num-envs", type=int, default=8,
        help="Parallel envs (default: 8)",
    )
    parser.add_argument(
        "--zoo-dir", type=Path, default=None,
        help="Zoo directory (default: models/zoo/)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("BUILDING MODEL ZOO")
    print("=" * 60)
    print(f"  N values: {args.n_values}")
    print(f"  IPPO steps: {args.ippo_steps:,}")
    print(f"  Parallel envs: {args.num_envs}")

    t0 = time.perf_counter()

    build_ippo_zoo(
        n_values=args.n_values,
        ippo_steps=args.ippo_steps,
        num_envs=args.num_envs,
        zoo_dir=args.zoo_dir,
    )

    total = time.perf_counter() - t0
    print(f"\n{'='*60}")
    print(f"ZOO BUILD COMPLETE ({total:.1f}s)")
    print(f"{'='*60}")
    print_zoo(args.zoo_dir)


if __name__ == "__main__":
    main()
