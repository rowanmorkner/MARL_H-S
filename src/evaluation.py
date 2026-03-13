"""
Paired Control vs Treatment evaluation pipeline.

Runs matched-seed episodes through both a Control (IPPO) model and a Treatment
(Hub + landlord) model, recording per-landlord-month panel data to DuckDB.
"""

from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO

from src.config import SimulationConfig
from src.db import get_db, init_schema, insert_panel_rows, insert_tenant_snapshot_rows
from src.environment.housing_env import HousingMarketEnv
from src.environment.hub_spoke_env import HubSpokeHousingMarketEnv
from src.training import create_frozen_hub_policy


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
) -> tuple[list[tuple], list[tuple]]:
    """
    Run one evaluation episode and return (panel_rows, tenant_rows).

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
    tenant_rows: list[tuple] = []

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

        # --- Tenant snapshot (with per-tenant elasticity) ---
        tenants = env._engine.tenants  # (num_tenants, 6)
        elasticities = env._engine.compute_elasticities(env._prices)
        for tid in range(tenants.shape[0]):
            tenant_rows.append((
                t, tid,
                float(tenants[tid, 0]),  # income
                float(tenants[tid, 1]),  # current_rent
                int(tenants[tid, 2]),    # landlord_id
                int(tenants[tid, 3]),    # lease_timer
                float(tenants[tid, 4]),  # brand_pref
                float(tenants[tid, 5]),  # commute_cost
                float(elasticities[tid]),  # own-price elasticity
            ))

        # --- Check termination ---
        if is_multi_agent:
            if not env.agents:
                break
        else:
            if truncated:
                break

    return rows, tenant_rows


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
    all_tenant_rows: list[tuple] = []

    for ep in range(episodes):
        seed = base_seed + ep
        print(f"\n  Episode {ep}/{episodes} (seed={seed})")

        # --- Control ---
        print(f"    Running Control...")
        control_rows, control_tenant_rows = _run_episode(
            config, "control", control_model=control_model, seed=seed,
        )
        for row in control_rows:
            all_rows.append((
                experiment_id, ep, *row[:2],
                "control",
                *row[2:],
                N, seed,
            ))
        for row in control_tenant_rows:
            all_tenant_rows.append((experiment_id, ep, "control", *row))

        # --- Treatment (skip in control_only mode) ---
        if not control_only:
            print(f"    Running Treatment ({treatment_mode})...")
            K = num_adopted if num_adopted is not None else N // 2
            treatment_rows, treatment_tenant_rows = _run_episode(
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
            for row in treatment_tenant_rows:
                all_tenant_rows.append((experiment_id, ep, "treatment", *row))

    # Batch insert all rows
    print(f"\n  Inserting {len(all_rows)} panel rows into experiment_panel...")
    insert_panel_rows(conn, all_rows)
    print(f"  Inserting {len(all_tenant_rows)} tenant snapshot rows...")
    insert_tenant_snapshot_rows(conn, all_tenant_rows)
    conn.close()

    total = len(all_rows) + len(all_tenant_rows)
    print(f"  Done. {len(all_rows)} panel + {len(all_tenant_rows)} tenant rows "
          f"written for experiment '{experiment_id}'.")
    return len(all_rows)
