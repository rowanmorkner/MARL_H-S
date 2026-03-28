"""
Evaluation pipeline: run trained or rule-based agents through the housing
simulation and record per-landlord-month panel data to DuckDB.

Supports IPPO (control) and rule-based baseline (OccupancyRuleAgent).
"""

from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO

from src.agents.base import OccupancyRuleAgent
from src.config import SimulationConfig
from src.db import get_db, init_schema, insert_panel_rows, insert_tenant_snapshot_rows
from src.environment.housing_env import HousingMarketEnv


def _run_episode(
    config: SimulationConfig,
    mode: str,
    control_model: PPO | None = None,
    seed: int = 0,
) -> tuple[list[tuple], list[tuple]]:
    """
    Run one evaluation episode and return (panel_rows, tenant_rows).

    Args:
        mode: "control" or "rule_baseline".
    """
    N = config.num_landlords
    units = config.units_per_landlord

    # --- Create environment ---
    is_rule_based = mode == "rule_baseline"
    env = HousingMarketEnv(config=config)
    model = control_model  # unused for rule_baseline

    # --- Create rule-based agents if needed ---
    rule_agents = None
    if is_rule_based:
        target_occ = 1.0 - config.target_vacancy_rate
        rule_agents = [
            OccupancyRuleAgent(
                landlord_id=i,
                initial_price=config.initial_rent,
                target_occupancy=target_occ,
                price_floor=config.price_floor,
                price_ceiling=config.price_ceiling,
            )
            for i in range(N)
        ]

    # --- Reset ---
    observations, _ = env.reset(seed=seed)

    # Sync rule agents' prices to the environment's randomized initial prices
    if rule_agents is not None:
        for i, ra in enumerate(rule_agents):
            ra.reset(initial_price=float(env._prices[i]))

    rows: list[tuple] = []
    tenant_rows: list[tuple] = []

    for t in range(config.num_steps):
        # --- Step ---
        actions = {}
        if is_rule_based:
            for i, agent_name in enumerate(env.agents):
                occ = float(observations[agent_name][0])
                vacancy = float(observations[agent_name][4])
                a = rule_agents[i].act(occ, 0.0, vacancy)
                rule_agents[i].apply_action(a)
                actions[agent_name] = a
        else:
            for i, agent_name in enumerate(env.agents):
                a, _ = model.predict(observations[agent_name], deterministic=True)
                actions[agent_name] = int(a)
        observations, rewards, terminated, truncated, infos = env.step(actions)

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

            ll_action = int(actions[f"landlord_{i}"])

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
                None,  # hub_rec_action
                None,  # hub_rec_price
                ll_action,
                None,  # complied
                None,  # hub_reward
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
        if not env.agents:
            break

    return rows, tenant_rows


def run_experiment(
    control_model_path: str,
    config: SimulationConfig,
    episodes: int = 5,
    experiment_id: str = "experiment",
    db_path: Optional[Path] = None,
    base_seed: int = 1000,
    run_baseline: bool = False,
) -> int:
    """
    Run evaluation episodes and write results to DuckDB.

    Runs IPPO control episodes and optionally rule-based baseline episodes
    with matched seeds for comparison.

    Args:
        control_model_path: Path to the IPPO .zip model file.
        config: Simulation config (num_landlords, num_steps, etc.).
        episodes: Number of matched-seed episodes to run.
        experiment_id: Label for this experiment batch in the DB.
        db_path: DuckDB file path (uses default if None).
        base_seed: Seeds are base_seed + episode_id for reproducibility.
        run_baseline: If True, also run OccupancyRuleAgent baseline episodes
            with matched seeds for comparison against IPPO.

    Returns:
        Total number of panel rows inserted.
    """
    N = config.num_landlords

    # Load models
    print(f"  Loading control model: {control_model_path}")
    control_model = PPO.load(control_model_path, device="cpu")

    # Open DB and ensure schema exists
    conn = get_db(db_path)
    init_schema(conn)

    all_rows: list[tuple] = []
    all_tenant_rows: list[tuple] = []

    for ep in range(episodes):
        seed = base_seed + ep
        print(f"\n  Episode {ep}/{episodes} (seed={seed})")

        # --- Control (IPPO) ---
        print(f"    Running Control (IPPO)...")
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

        # --- Baseline (OccupancyRuleAgent, matched seed) ---
        if run_baseline:
            print(f"    Running Baseline (OccupancyRuleAgent)...")
            baseline_rows, baseline_tenant_rows = _run_episode(
                config, "rule_baseline", seed=seed,
            )
            for row in baseline_rows:
                all_rows.append((
                    experiment_id, ep, *row[:2],
                    "baseline",
                    *row[2:],
                    N, seed,
                ))
            for row in baseline_tenant_rows:
                all_tenant_rows.append((experiment_id, ep, "baseline", *row))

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
