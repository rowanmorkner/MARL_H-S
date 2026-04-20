"""
Evaluation pipeline: run trained or rule-based agents through the housing
simulation and record per-landlord-month panel data to DuckDB.

Supports three modes:
  - "shared"     — one PPO policy shared across all landlords
  - "independent"— N per-landlord PPO policies
  - "rule_based" — OccupancyRuleAgent heuristic
"""

from pathlib import Path
from typing import Optional, Union

import numpy as np
from stable_baselines3 import PPO

from src.agents.base import OccupancyRuleAgent
from src.config import SimulationConfig
from src.db import get_db, init_schema, insert_panel_rows, insert_tenant_snapshot_rows
from src.environment.housing_env import HousingMarketEnv


IPPOModel = Union[PPO, list[PPO]]


def _load_model(model_path: str) -> IPPOModel:
    """Load a shared (.zip file or dir with ippo_model.zip) or independent
    (dir with ippo_landlord_*.zip) model set."""
    p = Path(model_path)
    if p.is_dir():
        landlord_zips = sorted(p.glob("ippo_landlord_*.zip"))
        if landlord_zips:
            return [PPO.load(str(f), device="cpu") for f in landlord_zips]
        return PPO.load(str(p / "ippo_model.zip"), device="cpu")
    return PPO.load(str(p), device="cpu")


def _run_episode(
    config: SimulationConfig,
    model: IPPOModel | None = None,
    seed: int = 0,
) -> tuple[list[tuple], list[tuple]]:
    """
    Run one evaluation episode and return (panel_rows, tenant_rows).

    If model is None, uses OccupancyRuleAgent (rule_based mode).
    Otherwise uses the provided PPO model(s): a single PPO for shared weights
    or a list[PPO] of length N for independent weights.
    """
    N = config.num_landlords
    units = config.units_per_landlord
    is_rule_based = model is None

    env = HousingMarketEnv(config=config)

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

    observations, _ = env.reset(seed=seed)

    if rule_agents is not None:
        for i, ra in enumerate(rule_agents):
            ra.reset(initial_price=float(env._prices[i]))

    rows: list[tuple] = []
    tenant_rows: list[tuple] = []

    for t in range(config.num_steps):
        actions = {}
        if is_rule_based:
            for i, agent_name in enumerate(env.agents):
                occ = float(observations[agent_name][0])
                vacancy = float(observations[agent_name][4])
                a = rule_agents[i].act(occ, 0.0, vacancy)
                rule_agents[i].apply_action(a)
                actions[agent_name] = a
        else:
            is_list = isinstance(model, list)
            for i, agent_name in enumerate(env.agents):
                m = model[i] if is_list else model
                a, _ = m.predict(observations[agent_name], deterministic=True)
                actions[agent_name] = int(a)
        observations, rewards, terminated, truncated, infos = env.step(actions)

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
                None,  # hub_rec_action (legacy, always NULL post-pivot)
                None,  # hub_rec_price
                ll_action,
                None,  # complied
                None,  # hub_reward
            ))

        tenants = env._engine.tenants
        elasticities = env._engine.compute_elasticities(env._prices)
        for tid in range(tenants.shape[0]):
            tenant_rows.append((
                t, tid,
                float(tenants[tid, 0]),
                float(tenants[tid, 1]),
                int(tenants[tid, 2]),
                int(tenants[tid, 3]),
                float(tenants[tid, 4]),
                float(tenants[tid, 5]),
                float(elasticities[tid]),
            ))

        if not env.agents:
            break

    return rows, tenant_rows


def run_experiment(
    model_path: str | None,
    config: SimulationConfig,
    policy_mode: str = "shared",
    episodes: int = 5,
    experiment_id: str = "experiment",
    db_path: Optional[Path] = None,
    base_seed: int = 1000,
    run_rule_baseline: bool = False,
) -> int:
    """
    Run evaluation episodes and write results to DuckDB.

    Args:
        model_path: Path to trained IPPO artifact. For shared mode, a .zip file
            or a directory containing ippo_model.zip. For independent mode, a
            directory containing ippo_landlord_{i}.zip files. Pass None to run
            rule_based episodes only (requires run_rule_baseline=True).
        config: Simulation config.
        policy_mode: Tag used for IPPO rows in the DB. Must be "shared" or
            "independent". Ignored if model_path is None.
        episodes: Number of matched-seed episodes per mode.
        experiment_id: Label for this experiment batch in the DB.
        db_path: DuckDB file path (uses default if None).
        base_seed: Seeds are base_seed + episode_id for reproducibility.
        run_rule_baseline: If True, also run OccupancyRuleAgent episodes
            with matched seeds, tagged "rule_based" in the DB.

    Returns:
        Total number of panel rows inserted.
    """
    if model_path is not None and policy_mode not in ("shared", "independent"):
        raise ValueError(
            f"policy_mode must be 'shared' or 'independent' when model_path "
            f"is provided, got '{policy_mode}'"
        )
    if model_path is None and not run_rule_baseline:
        raise ValueError(
            "Nothing to evaluate: pass model_path or set run_rule_baseline=True."
        )

    N = config.num_landlords

    model: IPPOModel | None = None
    if model_path is not None:
        print(f"  Loading {policy_mode} model from: {model_path}")
        model = _load_model(model_path)
        if isinstance(model, list):
            print(f"    Loaded {len(model)} independent landlord models.")

    conn = get_db(db_path)
    init_schema(conn)

    all_rows: list[tuple] = []
    all_tenant_rows: list[tuple] = []

    for ep in range(episodes):
        seed = base_seed + ep
        print(f"\n  Episode {ep}/{episodes} (seed={seed})")

        if model is not None:
            print(f"    Running IPPO ({policy_mode})...")
            ippo_rows, ippo_tenant_rows = _run_episode(
                config, model=model, seed=seed,
            )
            for row in ippo_rows:
                all_rows.append((
                    experiment_id, ep, *row[:2],
                    policy_mode,
                    *row[2:],
                    N, seed,
                ))
            for row in ippo_tenant_rows:
                all_tenant_rows.append((experiment_id, ep, policy_mode, *row))

        if run_rule_baseline:
            print(f"    Running Rule-Based (OccupancyRuleAgent)...")
            rule_rows, rule_tenant_rows = _run_episode(
                config, model=None, seed=seed,
            )
            for row in rule_rows:
                all_rows.append((
                    experiment_id, ep, *row[:2],
                    "rule_based",
                    *row[2:],
                    N, seed,
                ))
            for row in rule_tenant_rows:
                all_tenant_rows.append((experiment_id, ep, "rule_based", *row))

    print(f"\n  Inserting {len(all_rows)} panel rows into experiment_panel...")
    insert_panel_rows(conn, all_rows)
    print(f"  Inserting {len(all_tenant_rows)} tenant snapshot rows...")
    insert_tenant_snapshot_rows(conn, all_tenant_rows)
    conn.close()

    print(f"  Done. {len(all_rows)} panel + {len(all_tenant_rows)} tenant rows "
          f"written for experiment '{experiment_id}'.")
    return len(all_rows)
