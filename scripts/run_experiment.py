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


def _run_control_episode(
    config: SimulationConfig,
    control_model: PPO,
    seed: int,
) -> list[tuple]:
    """
    Run one Control (IPPO) episode and return panel rows.

    Each landlord acts independently using the shared IPPO model.
    Hub-related columns are None for control rows.
    """
    env = HousingMarketEnv(config=config)
    observations, _ = env.reset(seed=seed)
    N = config.num_landlords
    units = config.units_per_landlord
    rows: list[tuple] = []

    for t in range(config.num_steps):
        # Build actions from the IPPO model (one prediction per agent)
        actions = {}
        for i, agent in enumerate(env.agents):
            obs = observations[agent]
            action, _ = control_model.predict(obs, deterministic=True)
            actions[agent] = int(action)

        observations, rewards, terminated, truncated, infos = env.step(actions)

        # Extract per-landlord data from env internals
        result = env._last_result
        assert result is not None
        assert env._engine is not None
        market_mean_price = float(np.mean(env._prices))
        vacancy_rate = float(result.vacancies / config.num_tenants)

        for i in range(N):
            revenue_i = float(result.revenue[i])
            cost_i = float(config.marginal_cost * units)
            profit_i = revenue_i - cost_i
            # Expiry risk: fraction of this landlord's tenants with expiring leases
            expiring = env._engine.get_expiring_leases(i)
            tenant_count = float(result.occupancy[i]) * units
            expiry_risk = float(expiring / (tenant_count + 1.0))

            rows.append((
                t, i,                              # timestep, landlord_id
                float(env._prices[i]),             # price
                float(result.occupancy[i]),        # occupancy
                revenue_i,                         # revenue
                profit_i,                          # profit
                vacancy_rate,                      # vacancy_rate
                market_mean_price,                 # market_mean_price
                int(result.moves),                 # moves
                expiry_risk,                       # expiry_risk
                None,                              # hub_recommendation_action (N/A)
                None,                              # hub_recommended_price (N/A)
                int(actions[f"landlord_{i}"]),      # landlord_action
                None,                              # complied (N/A)
                None,                              # hub_reward (N/A)
            ))

        # Stop if episode ended
        if not env.agents:
            break

    return rows


def _run_treatment_episode(
    config: SimulationConfig,
    hub_model: PPO,
    landlord_model: PPO,
    seed: int,
) -> list[tuple]:
    """
    Run one Treatment (Hub + landlords) episode and return panel rows.

    The Hub observes full state and recommends actions; landlords act
    independently but receive hub recommendations in their observations.
    """
    N = config.num_landlords
    units = config.units_per_landlord

    # Create frozen hub policy callable for the env
    hub_policy = create_frozen_hub_policy(hub_model, N)

    env = HubSpokeHousingMarketEnv(config=config, hub_policy=hub_policy)
    observations, _ = env.reset(seed=seed)
    rows: list[tuple] = []

    for t in range(config.num_steps):
        # Build actions from the landlord model
        actions = {}
        for i, agent in enumerate(env.agents):
            obs = observations[agent]
            action, _ = landlord_model.predict(obs, deterministic=True)
            actions[agent] = int(action)

        observations, rewards, terminated, truncated, infos = env.step(actions)

        # Extract per-landlord data
        result = env._last_result
        assert result is not None
        assert env._engine is not None
        market_mean_price = float(np.mean(env._prices))
        vacancy_rate = float(result.vacancies / config.num_tenants)
        hub_reward = float(env._last_hub_reward)

        for i in range(N):
            agent = f"landlord_{i}"
            revenue_i = float(result.revenue[i])
            cost_i = float(config.marginal_cost * units)
            profit_i = revenue_i - cost_i
            expiring = env._engine.get_expiring_leases(i)
            tenant_count = float(result.occupancy[i]) * units
            expiry_risk = float(expiring / (tenant_count + 1.0))

            # Treatment-specific fields from infos
            info = infos[agent]
            hub_rec_action = int(info["hub_recommendation"])
            hub_rec_price = float(info["recommended_price"])
            complied = float(info["complied"])

            rows.append((
                t, i,                              # timestep, landlord_id
                float(env._prices[i]),             # price
                float(result.occupancy[i]),        # occupancy
                revenue_i,                         # revenue
                profit_i,                          # profit
                vacancy_rate,                      # vacancy_rate
                market_mean_price,                 # market_mean_price
                int(result.moves),                 # moves
                expiry_risk,                       # expiry_risk
                hub_rec_action,                    # hub_recommendation_action
                hub_rec_price,                     # hub_recommended_price
                int(actions[agent]),               # landlord_action
                complied,                          # complied
                hub_reward,                        # hub_reward
            ))

        if not env.agents:
            break

    return rows


def _run_direct_pricing_episode(
    config: SimulationConfig,
    hub_model: PPO,
    seed: int,
) -> list[tuple]:
    """
    Run one Treatment episode with direct hub pricing and return panel rows.

    The hub directly controls all landlord prices — no landlord policies.
    Hub actions are applied as price multipliers. Compliance is always 1.0
    (hub action = landlord action by definition).
    """
    from src.environment.hub_direct_env import HubDirectPricingEnv

    N = config.num_landlords
    units = config.units_per_landlord

    env = HubDirectPricingEnv(config=config)
    obs, _ = env.reset(seed=seed)
    rows: list[tuple] = []

    for t in range(config.num_steps):
        action, _ = hub_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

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

            rows.append((
                t, i,                              # timestep, landlord_id
                float(env._prices[i]),             # price
                float(result.occupancy[i]),        # occupancy
                revenue_i,                         # revenue
                profit_i,                          # profit
                vacancy_rate,                      # vacancy_rate
                market_mean_price,                 # market_mean_price
                int(result.moves),                 # moves
                expiry_risk,                       # expiry_risk
                int(action[i]),                    # hub_recommendation_action (= actual action)
                float(env._prices[i]),             # hub_recommended_price (= actual price)
                int(action[i]),                    # landlord_action (= hub action)
                1.0,                               # complied (always 1.0 in direct mode)
                float(reward),                     # hub_reward
            ))

        if truncated:
            break

    return rows


def _run_partial_adoption_episode(
    config: SimulationConfig,
    hub_model: PPO,
    frozen_ippo: PPO,
    num_adopted: int,
    seed: int,
) -> list[tuple]:
    """
    Run one Treatment episode with partial hub adoption and return panel rows.

    The hub controls landlords 0..K-1, frozen IPPO controls K..N-1.
    Hub actions are applied directly as price multipliers for adopted landlords.
    Compliance is 1.0 for adopted landlords, N/A for independent ones.
    """
    from src.environment.hub_partial_env import HubPartialAdoptionEnv

    N = config.num_landlords
    K = num_adopted
    units = config.units_per_landlord

    env = HubPartialAdoptionEnv(
        config=config,
        frozen_ippo=frozen_ippo,
        num_adopted=K,
    )
    obs, _ = env.reset(seed=seed)
    rows: list[tuple] = []

    for t in range(config.num_steps):
        action, _ = hub_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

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

            is_adopted = i < K
            if is_adopted:
                hub_action = int(action[i])
                hub_price = float(env._prices[i])
                complied = 1.0
                hub_reward = float(reward)
            else:
                hub_action = None
                hub_price = None
                complied = None
                hub_reward = None

            rows.append((
                t, i,                              # timestep, landlord_id
                float(env._prices[i]),             # price
                float(result.occupancy[i]),        # occupancy
                revenue_i,                         # revenue
                profit_i,                          # profit
                vacancy_rate,                      # vacancy_rate
                market_mean_price,                 # market_mean_price
                int(result.moves),                 # moves
                expiry_risk,                       # expiry_risk
                hub_action,                        # hub_recommendation_action
                hub_price,                         # hub_recommended_price
                hub_action if is_adopted else None, # landlord_action
                complied,                          # complied
                hub_reward,                        # hub_reward
            ))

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
    Run paired Control vs Treatment episodes and write results to DuckDB.

    Args:
        control_model_path: Path to the IPPO .zip model file.
        treatment_dir: Directory containing hub_model.zip (and landlord_model.zip
            for two_level mode).
        config: Simulation config (num_landlords, num_steps, etc.).
        episodes: Number of matched-seed episodes to run.
        experiment_id: Label for this experiment batch in the DB.
        db_path: DuckDB file path (uses default if None).
        base_seed: Seeds are base_seed + episode_id for reproducibility.
        treatment_mode: "two_level" (hub recommends, landlords decide) or
            "direct" (hub sets prices directly).

    Returns:
        Total number of panel rows inserted.
    """
    N = config.num_landlords

    # Load models
    print(f"  Loading control model: {control_model_path}")
    control_model = PPO.load(control_model_path, device="cpu")

    treatment_dir_path = Path(treatment_dir)
    hub_model_path = treatment_dir_path / "hub_model.zip"
    print(f"  Loading hub model: {hub_model_path}")
    hub_model = PPO.load(str(hub_model_path), device="cpu")

    landlord_model = None
    if treatment_mode == "two_level":
        landlord_model_path = treatment_dir_path / "landlord_model.zip"
        print(f"  Loading landlord model: {landlord_model_path}")
        landlord_model = PPO.load(str(landlord_model_path), device="cpu")

    # For partial mode, load frozen IPPO once (reused across episodes)
    # Prefer retrained IPPO from treatment_dir (two-level training),
    # fall back to control model (single-pass training)
    frozen_ippo_for_eval = None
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
        control_rows = _run_control_episode(config, control_model, seed)
        for row in control_rows:
            all_rows.append((
                experiment_id, ep, *row[:2],
                "control",
                *row[2:],
                N, seed,
            ))

        # --- Treatment ---
        print(f"    Running Treatment ({treatment_mode})...")
        if treatment_mode == "partial":
            K = num_adopted if num_adopted is not None else N // 2
            treatment_rows = _run_partial_adoption_episode(
                config, hub_model, frozen_ippo_for_eval, K, seed,
            )
        elif treatment_mode == "direct":
            treatment_rows = _run_direct_pricing_episode(
                config, hub_model, seed,
            )
        else:
            assert landlord_model is not None
            treatment_rows = _run_treatment_episode(
                config, hub_model, landlord_model, seed,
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
