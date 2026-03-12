#!/usr/bin/env python3
"""
Data Collection Script - Run simulation and store results in DuckDB.

Outputs (per run):
  data/marl.duckdb            - All simulation data (runs, market_history, tenant_history, summary_stats)
  data/<run-name>/run_N/
    summary_stats.txt          - Human-readable summary
    plots/                     - Analysis PNGs (price trajectories, occupancy, tenant mobility)

Usage:
    python scripts/collect_data.py                       # OccupancyRuleAgent
    python scripts/collect_data.py --model ippo_7        # RLAgent
    python scripts/collect_data.py --model random        # RandomAgent
"""

import argparse
import re
from pathlib import Path
from typing import List

import numpy as np

_PROJECT_ROOT = Path(__file__).parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"
_DATA_DIR = _PROJECT_ROOT / "data"

from src.config import add_simulation_args, sim_config_from_args, SimulationConfig
from src.utils import next_sequential_dir
from src.physics.engine import PhysicsEngine
from src.physics.constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST
)
from src.agents import OccupancyRuleAgent, RandomAgent, RLAgent, BaseAgent
from src.db import get_db, init_schema, create_run, insert_market_rows, insert_tenant_rows, insert_summary_stats
from src.analysis.report import generate_report_from_db

# Shorthand aliases for --model flag
_AGENT_ALIASES = {
    "occ": "OccupancyRuleAgent",
    "random": "RandomAgent",
}


from dataclasses import dataclass


@dataclass
class ResolvedModel:
    """Parsed result of the --model flag."""
    agent_type: str       # "OccupancyRuleAgent" | "RLAgent" | "RandomAgent"
    model_path: str       # Path to .zip for RLAgent, empty otherwise
    run_name: str         # Directory name under data/


def _resolve_model(model_arg: str) -> ResolvedModel:
    """Resolve a --model shorthand into agent type, model path, and run name.

    Accepts:
      - "occ"      -> OccupancyRuleAgent, no model, run_name="occ"
      - "random"   -> RandomAgent, no model, run_name="random"
      - "ippo_7"   -> RLAgent, models/ippo_7/ippo_model.zip, run_name="ippo_7"
      - Full path  -> RLAgent, that path, run_name inferred from path
    """
    # Check shorthand aliases first
    if model_arg in _AGENT_ALIASES:
        return ResolvedModel(
            agent_type=_AGENT_ALIASES[model_arg],
            model_path="",
            run_name=model_arg,
        )

    # Check if it's an ippo_N shorthand (resolve to model directory)
    if re.fullmatch(r"ippo_\d+", model_arg):
        model_zip = _MODELS_DIR / model_arg / "ippo_model.zip"
        if not model_zip.exists():
            raise FileNotFoundError(
                f"Model not found: {model_zip}\n"
                f"Train first with: uv run python scripts/train_ippo.py --save-dir models/{model_arg}"
            )
        return ResolvedModel(
            agent_type="RLAgent",
            model_path=str(model_zip),
            run_name=model_arg,
        )

    # Treat as a direct path to a model .zip
    model_path = Path(model_arg)
    if model_path.exists() and model_path.suffix == ".zip":
        # Infer run name from parent directory (e.g. models/my_model/file.zip -> my_model)
        run_name = model_path.parent.name or "rl"
        return ResolvedModel(
            agent_type="RLAgent",
            model_path=str(model_path),
            run_name=run_name,
        )

    raise ValueError(
        f"Unknown model: '{model_arg}'\n"
        f"Valid options: 'occ', 'random', 'ippo_N', or a path to a .zip model file"
    )


def _next_run_number(run_name: str) -> int:
    """Find the next sequential run number for a given run_name."""
    next_dir = next_sequential_dir(_DATA_DIR / run_name, "run")
    # Extract the integer suffix from the path name (e.g. "run_3" -> 3)
    return int(next_dir.name.split("_", 1)[1])


# Flush tenant/market buffers every N timesteps
_FLUSH_INTERVAL = 10


def run_simulation_with_logging(
    agents: List[BaseAgent],
    engine: PhysicsEngine,
    num_steps: int,
    conn,
    run_id: int,
) -> None:
    """Run simulation and batch-insert rows into DuckDB."""
    num_tenants = engine.num_tenants
    market_buf: list[tuple] = []
    tenant_buf: list[tuple] = []

    for step in range(num_steps):
        # Get current prices from agents
        current_prices = np.array(
            [agent.get_price() for agent in agents], dtype=np.float32
        )

        # Run physics step
        result = engine.step(current_prices)
        market_vacancy = result.vacancies / num_tenants

        # Buffer tenant rows
        tenants = engine.tenants
        for tenant_id in range(num_tenants):
            tenant_buf.append((
                step,
                tenant_id,
                float(tenants[tenant_id, INCOME]),
                float(tenants[tenant_id, CURRENT_RENT]),
                int(tenants[tenant_id, LANDLORD_ID]),
                int(tenants[tenant_id, LEASE_TIMER]),
                float(tenants[tenant_id, BRAND_PREF]),
                float(tenants[tenant_id, COMMUTE_COST]),
            ))

        # Buffer market rows
        for landlord_id, agent in enumerate(agents):
            market_buf.append((
                step,
                landlord_id,
                float(agent.get_price()),
                float(result.occupancy[landlord_id]),
                float(result.revenue[landlord_id]),
                int(result.moves),
                int(result.vacancies),
                float(market_vacancy),
            ))

        # Flush buffers periodically
        if (step + 1) % _FLUSH_INTERVAL == 0:
            insert_market_rows(conn, run_id, market_buf)
            insert_tenant_rows(conn, run_id, tenant_buf)
            market_buf.clear()
            tenant_buf.clear()

        # Agents decide next action
        market_mean_price = float(np.mean(current_prices))
        for i, agent in enumerate(agents):
            if isinstance(agent, RLAgent):
                my_tenant_count = result.occupancy[i] * num_tenants
                expiring = engine.get_expiring_leases(i)
                expiry_risk = expiring / (my_tenant_count + 1.0)
                agent.set_market_state(expiry_risk, market_mean_price)

            action = agent.act(
                occupancy=result.occupancy[i],
                revenue=result.revenue[i],
                market_vacancy=market_vacancy,
            )
            agent.apply_action(action)

        # Progress indicator
        if (step + 1) % 12 == 0:
            print(f"  Step {step + 1}/{num_steps} (Year {(step + 1) // 12})")

    # Flush remaining rows
    if market_buf:
        insert_market_rows(conn, run_id, market_buf)
    if tenant_buf:
        insert_tenant_rows(conn, run_id, tenant_buf)


def _create_agents(
    config: SimulationConfig,
    initial_prices: np.ndarray,
    stochastic: bool = False,
) -> List[BaseAgent]:
    """Factory: create agents based on config.agent_type."""
    agents: List[BaseAgent] = []
    for i in range(config.num_landlords):
        if config.agent_type == "RLAgent":
            agents.append(RLAgent(
                landlord_id=i,
                initial_price=initial_prices[i],
                model_path=config.rl_model_path,
                num_tenants=config.num_tenants,
                num_landlords=config.num_landlords,
                deterministic=not stochastic,
            ))
        elif config.agent_type == "RandomAgent":
            agents.append(RandomAgent(
                landlord_id=i,
                initial_price=initial_prices[i],
                seed=config.seed + i,
            ))
        else:
            agents.append(OccupancyRuleAgent(
                landlord_id=i,
                initial_price=initial_prices[i],
                target_occupancy=config.target_occupancy,
                num_landlords=config.num_landlords,
            ))
    return agents


def main():
    parser = argparse.ArgumentParser(description="Run simulation and store results in DuckDB")

    # --- Collection-specific flags ---
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model shorthand: 'occ', 'random', 'ippo_N', or path to .zip (default: occ)",
    )
    parser.add_argument(
        "--stochastic", action="store_true",
        help="Use stochastic (sampling) inference for RLAgent",
    )
    parser.add_argument(
        "--no-analyze", action="store_true",
        help="Skip generating analysis plots after simulation",
    )

    # --- Shared simulation flags (from config.py) ---
    add_simulation_args(parser)

    args = parser.parse_args()

    # Resolve --model shorthand into agent type, model path, and run name
    resolved = _resolve_model(args.model or "occ")

    # Build config from CLI args
    config = sim_config_from_args(args)
    config.agent_type = resolved.agent_type
    config.rl_model_path = resolved.model_path

    # Auto-increment run number and create output directory (for plots)
    run_number = _next_run_number(resolved.run_name)
    run_dir = _DATA_DIR / resolved.run_name / f"run_{run_number}"
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DATA COLLECTION: Simulation -> DuckDB")
    print("=" * 60)
    print(f"\nRun: {run_dir.relative_to(_PROJECT_ROOT)}")
    print(f"\nParameters:")
    print(f"  Tenants: {config.num_tenants}")
    print(f"  Landlords: {config.num_landlords}")
    print(f"  Excess supply: {config.excess_supply_ratio:.0%} "
          f"({config.units_per_landlord} units/landlord, "
          f"{config.total_units} total)")
    print(f"  Steps: {config.num_steps} months ({config.num_steps // 12} years)")
    print(f"  Starting price: ${config.initial_rent:,.2f}")
    print(f"  Seed: {config.seed}")
    print(f"  Model: {args.model or 'occ'} ({resolved.agent_type})")
    if resolved.model_path:
        print(f"  Model path: {resolved.model_path}")

    # Open DuckDB connection and create run record
    conn = get_db()
    init_schema(conn)
    run_id = create_run(conn, resolved.run_name, run_number, config, resolved.agent_type)
    print(f"  DB run_id: {run_id}")

    # Initialize physics engine
    engine = PhysicsEngine(config)

    # Sample episode rent from log-uniform range and add per-landlord noise
    from src.environment import sample_episode_rent
    rng = np.random.default_rng(config.seed)
    episode_rent = sample_episode_rent(rng, config)
    spread = config.initial_price_noise
    initial_prices = episode_rent * rng.uniform(1.0 - spread, 1.0 + spread, config.num_landlords)

    # Create agents
    agents = _create_agents(config, initial_prices, stochastic=args.stochastic)

    print(f"\nAgent types: {[type(a).__name__ for a in agents]}")
    print("\nRunning simulation...")

    run_simulation_with_logging(
        agents=agents,
        engine=engine,
        num_steps=config.num_steps,
        conn=conn,
        run_id=run_id,
    )

    # Row counts
    n_market = config.num_landlords * config.num_steps
    n_tenant = config.num_tenants * config.num_steps

    print("\n" + "=" * 60)
    print("DATA COLLECTION COMPLETE")
    print("=" * 60)
    run_rel = run_dir.relative_to(_PROJECT_ROOT)
    print(f"\n  DB: data/marl.duckdb (run_id={run_id})")
    print(f"  market_history: {n_market:,} rows")
    print(f"  tenant_history: {n_tenant:,} rows")

    # Generate analysis plots + summary stats unless --no-analyze
    if not args.no_analyze:
        print("\nGenerating analysis...")
        generate_report_from_db(
            conn=conn,
            run_id=run_id,
            output_dir=run_dir,
            config=config,
        )
        n_plots = len(list(plots_dir.glob("*.png"))) if plots_dir.exists() else 0
        print(f"  summary_stats.txt")
        print(f"  plots/: {n_plots} plots")

    conn.close()


if __name__ == "__main__":
    main()
