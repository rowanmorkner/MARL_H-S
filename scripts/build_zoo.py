#!/usr/bin/env python3
"""
Build the pretrained model zoo at standard N/K values.

Trains IPPO (control) and hub (partial adoption) models at several
market sizes and saves them to models/zoo/ for warm-starting future runs.

Usage:
    uv run python scripts/build_zoo.py
    uv run python scripts/build_zoo.py --ippo-only
    uv run python scripts/build_zoo.py --n-values 5 10 20
    uv run python scripts/build_zoo.py --ippo-steps 500000 --hub-steps 200000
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


def build_hub_zoo(
    nk_pairs: list[tuple[int, int]],
    hub_steps: int = 200_000,
    ippo_steps: int = 300_000,
    num_envs: int = 8,
    hub_arch: str = "attention",
    zoo_dir: Path | None = None,
) -> None:
    """Train and save hub partial-adoption models at each (N, K) pair."""
    from src.training import train_hub_partial, train_ippo, TrainingConfig, freeze_policy, _PickleSafeIPPOPolicy
    from src.model_zoo import load_ippo_from_zoo

    for n, k in nk_pairs:
        print(f"\n{'='*60}")
        print(f"BUILDING HUB: K={k}/{n}")
        print(f"{'='*60}")

        config = _build_sim_config(n)

        # Try to load IPPO from zoo, otherwise train fresh
        ippo_model = load_ippo_from_zoo(n, zoo_dir)
        if ippo_model is None:
            print(f"  No IPPO in zoo for N={n}, training fresh...")
            episodes = max(1, ippo_steps // (config.num_steps * n))
            tc = TrainingConfig(episodes=episodes, batch_size=min(1920, config.num_steps * n * num_envs))
            ippo_result = train_ippo(
                sim_config=config, train_config=tc,
                save_dir=None, verbose=0, num_vec_envs=num_envs,
            )
            ippo_model = ippo_result["landlord_model"]

            # Save the IPPO too
            save_to_zoo(
                model=ippo_model, model_type="ippo",
                num_landlords=n, eval_reward=ippo_result["total_eval_reward"],
                training_steps=ippo_result["total_timesteps"], zoo_dir=zoo_dir,
            )

        # Build hub policy kwargs
        if hub_arch == "attention":
            from src.agents.hub_attention import HubAttentionExtractor
            hub_policy_kwargs = dict(
                features_extractor_class=HubAttentionExtractor,
                features_extractor_kwargs={
                    "num_landlords": n,
                    "embed_dim": 32,
                    "num_heads": 2,
                },
                net_arch=[64, 64],
            )
        else:
            hub_policy_kwargs = None

        # Create frozen IPPO for hub training
        freeze_policy(ippo_model)
        safe_ippo = _PickleSafeIPPOPolicy(ippo_model)

        t0 = time.perf_counter()
        hub_result = train_hub_partial(
            sim_config=config,
            frozen_ippo_policy=safe_ippo,
            total_timesteps=hub_steps,
            num_adopted=k,
            learning_rate=3e-4,
            batch_size=min(1920, config.num_steps * num_envs),
            save_dir=None,
            verbose=1,
            num_vec_envs=num_envs,
            hub_policy_kwargs=hub_policy_kwargs,
        )
        elapsed = time.perf_counter() - t0

        path = save_to_zoo(
            model=hub_result["hub_model"],
            model_type="hub_partial",
            num_landlords=n,
            num_adopted=k,
            architecture=hub_arch,
            eval_reward=hub_result["mean_eval_reward"],
            training_steps=hub_steps,
            zoo_dir=zoo_dir,
        )
        print(f"  Saved to {path} ({elapsed:.1f}s, reward={hub_result['mean_eval_reward']:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Build pretrained model zoo")
    parser.add_argument(
        "--n-values", type=int, nargs="+", default=[5, 10, 15, 20],
        help="Number of landlords to train IPPO models for (default: 5 10 15 20)",
    )
    parser.add_argument(
        "--k-ratios", type=float, nargs="+", default=[0.5],
        help="Fraction of landlords adopted by hub (default: 0.5)",
    )
    parser.add_argument(
        "--ippo-steps", type=int, default=300_000,
        help="Total IPPO training timesteps per N (default: 300000)",
    )
    parser.add_argument(
        "--hub-steps", type=int, default=200_000,
        help="Total hub training timesteps per (N,K) (default: 200000)",
    )
    parser.add_argument(
        "--num-envs", type=int, default=8,
        help="Parallel envs (default: 8)",
    )
    parser.add_argument(
        "--hub-arch", choices=["attention", "mlp"], default="attention",
        help="Hub architecture (default: attention)",
    )
    parser.add_argument(
        "--ippo-only", action="store_true",
        help="Only build IPPO models (skip hub)",
    )
    parser.add_argument(
        "--hub-only", action="store_true",
        help="Only build hub models (skip IPPO)",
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
    print(f"  K ratios: {args.k_ratios}")
    print(f"  IPPO steps: {args.ippo_steps:,}")
    print(f"  Hub steps: {args.hub_steps:,}")
    print(f"  Hub arch: {args.hub_arch}")
    print(f"  Parallel envs: {args.num_envs}")

    t0 = time.perf_counter()

    # Build IPPO models
    if not args.hub_only:
        build_ippo_zoo(
            n_values=args.n_values,
            ippo_steps=args.ippo_steps,
            num_envs=args.num_envs,
            zoo_dir=args.zoo_dir,
        )

    # Build hub models
    if not args.ippo_only:
        nk_pairs = []
        for n in args.n_values:
            for ratio in args.k_ratios:
                k = max(1, int(n * ratio))
                if k < n:  # K must be < N
                    nk_pairs.append((n, k))

        build_hub_zoo(
            nk_pairs=nk_pairs,
            hub_steps=args.hub_steps,
            ippo_steps=args.ippo_steps,
            num_envs=args.num_envs,
            hub_arch=args.hub_arch,
            zoo_dir=args.zoo_dir,
        )

    total = time.perf_counter() - t0
    print(f"\n{'='*60}")
    print(f"ZOO BUILD COMPLETE ({total:.1f}s)")
    print(f"{'='*60}")
    print_zoo(args.zoo_dir)


if __name__ == "__main__":
    main()
