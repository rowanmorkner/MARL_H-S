#!/usr/bin/env python3
"""
Paired Control vs Treatment evaluation pipeline.

Runs matched-seed episodes through both a Control (IPPO) model and a Treatment
(Hub + landlord) model, recording per-landlord-month panel data to DuckDB.

Works at any scale — diagnostic (5 episodes x 60 steps) or full (50 x 120).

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
from typing import Optional

import numpy as np
from stable_baselines3 import PPO

from src.config import SimulationConfig, add_simulation_args, sim_config_from_args
from src.db import get_db, init_schema, insert_panel_rows
from src.environment.housing_env import HousingMarketEnv
from src.environment.hub_spoke_env import HubSpokeHousingMarketEnv
from src.training import create_frozen_hub_policy

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _extract_hub_fields(mode, i, env, action, infos, reward, num_adopted=None):
    """Extract hub-related columns for a single landlord row.

    Returns (hub_rec_action, hub_rec_price, landlord_action, complied, hub_reward).
    """
    if mode == "control":
        return None, None, int(action[f"landlord_{i}"]), None, None

    if mode == "two_level":
        agent = f"landlord_{i}"
        info = infos[agent]
        return (
            int(info["hub_recommendation"]),
            float(info["recommended_price"]),
            int(action[agent]),
            float(info["complied"]),
            float(env._last_hub_reward),
        )

    if mode == "direct":
        return (
            int(action[i]),
            float(env._prices[i]),
            int(action[i]),
            1.0,
            float(reward),
        )

    # partial
    K = num_adopted
    is_adopted = i < K
    if is_adopted:
        return int(action[i]), float(env._prices[i]), int(action[i]), 1.0, float(reward)
    return None, None, None, None, None


def _run_episode(
    config: SimulationConfig,
    mode: str,
    control_model: PPO | None = None,
    hub_model: PPO | None = None,
    landlord_model: PPO | None = None,
    frozen_ippo: PPO | None = None,
    num_adopted: int | None = None,
    seed: int = 0,
) -> list[tuple]:
    """
    Run one evaluation episode and return panel rows.

    Args:
        mode: "control", "two_level", "direct", or "partial".
    """
    N = config.num_landlords
    units = config.units_per_landlord

    # --- Create environment ---
    is_multi_agent = mode in ("control", "two_level")

    if mode == "control":
        env = HousingMarketEnv(config=config)
        model = control_model
    elif mode == "two_level":
        hub_policy = create_frozen_hub_policy(hub_model, N)
        env = HubSpokeHousingMarketEnv(config=config, hub_policy=hub_policy)
        model = landlord_model
    elif mode == "direct":
        from src.environment.hub_direct_env import HubDirectPricingEnv
        env = HubDirectPricingEnv(config=config)
        model = hub_model
    else:  # partial
        from src.environment.hub_partial_env import HubPartialAdoptionEnv
        env = HubPartialAdoptionEnv(
            config=config, frozen_ippo=frozen_ippo, num_adopted=num_adopted,
        )
        model = hub_model

    # --- Reset ---
    if is_multi_agent:
        observations, _ = env.reset(seed=seed)
    else:
        obs, _ = env.reset(seed=seed)

    rows: list[tuple] = []

    for t in range(config.num_steps):
        # --- Step ---
        if is_multi_agent:
            actions = {}
            for i, agent in enumerate(env.agents):
                a, _ = model.predict(observations[agent], deterministic=True)
                actions[agent] = int(a)
            observations, rewards, terminated, truncated, infos = env.step(actions)
            action = actions  # for _extract_hub_fields
            reward = None
        else:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, infos = env.step(action)

        # --- Extract common metrics ---
        result = env._last_result
        assert result is not None
        assert env._engine is not None
        market_mean_price = float(np.mean(env._prices))
        vacancy_rate = float(result.vacancies / config.num_tenants)

        for i in range(N):
            revenue_i = float(result.revenue[i])
            cost_i = float(config.marginal_cost * units)
            profit_i = revenue_i - cost_i
            expiring = env._engine.get_expiring_leases(i)
            tenant_count = float(result.occupancy[i]) * units
            expiry_risk = float(expiring / (tenant_count + 1.0))

            hub_rec, hub_price, ll_action, complied, hub_rew = _extract_hub_fields(
                mode, i, env, action, infos, reward, num_adopted,
            )

            rows.append((
                t, i,
                float(env._prices[i]),
                float(result.occupancy[i]),
                revenue_i,
                profit_i,
                vacancy_rate,
                market_mean_price,
                int(result.moves),
                expiry_risk,
                hub_rec,
                hub_price,
                ll_action,
                complied,
                hub_rew,
            ))

        # --- Check termination ---
        if is_multi_agent:
            if not env.agents:
                break
        else:
            if truncated:
                break

    return rows


def run_experiment(
    control_model_path: str,
    treatment_dir: str,
    config: SimulationConfig,
    episodes: int = 5,
    experiment_id: str = "experiment",
    db_path: Optional[Path] = None,
    base_seed: int = 1000,
    treatment_mode: str = "two_level",
    num_adopted: Optional[int] = None,
) -> int:
    """
    Run evaluation episodes and write results to DuckDB.

    Supports paired Control vs Treatment evaluation, or control-only mode
    (set treatment_mode="control_only").

    Args:
        control_model_path: Path to the IPPO .zip model file.
        treatment_dir: Directory containing hub_model.zip (and landlord_model.zip
            for two_level mode). Ignored when treatment_mode="control_only".
        config: Simulation config (num_landlords, num_steps, etc.).
        episodes: Number of matched-seed episodes to run.
        experiment_id: Label for this experiment batch in the DB.
        db_path: DuckDB file path (uses default if None).
        base_seed: Seeds are base_seed + episode_id for reproducibility.
        treatment_mode: "two_level", "direct", "partial", or "control_only".

    Returns:
        Total number of panel rows inserted.
    """
    N = config.num_landlords
    control_only = treatment_mode == "control_only"

    # Load models
    print(f"  Loading control model: {control_model_path}")
    control_model = PPO.load(control_model_path, device="cpu")

    hub_model = None
    landlord_model = None
    frozen_ippo_for_eval = None

    if not control_only:
        treatment_dir_path = Path(treatment_dir)
        hub_model_path = treatment_dir_path / "hub_model.zip"
        print(f"  Loading hub model: {hub_model_path}")
        hub_model = PPO.load(str(hub_model_path), device="cpu")

        if treatment_mode == "two_level":
            landlord_model_path = treatment_dir_path / "landlord_model.zip"
            print(f"  Loading landlord model: {landlord_model_path}")
            landlord_model = PPO.load(str(landlord_model_path), device="cpu")

        if treatment_mode == "partial":
            from src.training import freeze_policy
            retrained_ippo_path = treatment_dir_path / "ippo_model.zip"
            if retrained_ippo_path.exists():
                print(f"  Loading retrained IPPO: {retrained_ippo_path}")
                frozen_ippo_for_eval = PPO.load(str(retrained_ippo_path), device="cpu")
            else:
                print(f"  Loading control IPPO for independents: {control_model_path}")
                frozen_ippo_for_eval = PPO.load(control_model_path, device="cpu")
            freeze_policy(frozen_ippo_for_eval)

    # Open DB and ensure schema exists
    conn = get_db(db_path)
    init_schema(conn)

    all_rows: list[tuple] = []

    for ep in range(episodes):
        seed = base_seed + ep
        print(f"\n  Episode {ep}/{episodes} (seed={seed})")

        # --- Control ---
        print(f"    Running Control...")
        control_rows = _run_episode(config, "control", control_model=control_model, seed=seed)
        for row in control_rows:
            all_rows.append((
                experiment_id, ep, *row[:2],
                "control",
                *row[2:],
                N, seed,
            ))

        # --- Treatment (skip in control_only mode) ---
        if not control_only:
            print(f"    Running Treatment ({treatment_mode})...")
            K = num_adopted if num_adopted is not None else N // 2
            treatment_rows = _run_episode(
                config, treatment_mode,
                hub_model=hub_model,
                landlord_model=landlord_model,
                frozen_ippo=frozen_ippo_for_eval,
                num_adopted=K,
                seed=seed,
            )
            for row in treatment_rows:
                all_rows.append((
                    experiment_id, ep, *row[:2],
                    "treatment",
                    *row[2:],
                    N, seed,
                ))

    # Batch insert all rows
    print(f"\n  Inserting {len(all_rows)} panel rows into experiment_panel...")
    insert_panel_rows(conn, all_rows)
    conn.close()

    print(f"  Done. {len(all_rows)} rows written for experiment '{experiment_id}'.")
    return len(all_rows)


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
