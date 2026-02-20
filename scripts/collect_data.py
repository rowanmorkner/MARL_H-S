#!/usr/bin/env python3
"""
Data Collection Script - Export full simulation state to CSV.

Outputs (per run):
  data/<run-name>/run_N/
    tenant_history.csv   - Full tenant matrix at every timestep
    market_history.csv   - Per-landlord metrics per timestep
    summary_stats.txt    - Aggregate statistics
    plots/               - Analysis PNGs

Usage:
    python scripts/collect_data.py                       # OccupancyRuleAgent → data/occ/run_1/
    python scripts/collect_data.py --model ippo_7        # RLAgent → data/ippo_7/run_1/
    python scripts/collect_data.py --model random        # RandomAgent → data/random/run_1/
    python scripts/collect_data.py --model occ           # OccupancyRuleAgent → data/occ/run_1/
"""

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

_PROJECT_ROOT = Path(__file__).parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"
_DATA_DIR = _PROJECT_ROOT / "data"

from src.config import add_simulation_args, sim_config_from_args, SimulationConfig
from src.physics.engine import PhysicsEngine
from src.physics.constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST
)
from src.agents import OccupancyRuleAgent, RandomAgent, RLAgent, BaseAgent
from src.analysis.report import generate_report

# Shorthand aliases for --model flag
_AGENT_ALIASES = {
    "occ": "OccupancyRuleAgent",
    "random": "RandomAgent",
}


@dataclass
class ResolvedModel:
    """Parsed result of the --model flag."""
    agent_type: str       # "OccupancyRuleAgent" | "RLAgent" | "RandomAgent"
    model_path: str       # Path to .zip for RLAgent, empty otherwise
    run_name: str         # Directory name under data/


def _resolve_model(model_arg: str) -> ResolvedModel:
    """Resolve a --model shorthand into agent type, model path, and run name.

    Accepts:
      - "occ"      → OccupancyRuleAgent, no model, run_name="occ"
      - "random"   → RandomAgent, no model, run_name="random"
      - "ippo_7"   → RLAgent, models/ippo_7/ippo_model.zip, run_name="ippo_7"
      - Full path  → RLAgent, that path, run_name inferred from path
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
        # Infer run name from parent directory (e.g. models/my_model/file.zip → my_model)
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


def _next_run_dir(run_name: str) -> Path:
    """Find the next sequential run directory (data/<run_name>/run_1, run_2, ...).

    Scans existing run_N directories and returns run_{max+1}.
    """
    base = _DATA_DIR / run_name
    max_index = 0
    if base.exists():
        for entry in base.iterdir():
            match = re.fullmatch(r"run_(\d+)", entry.name)
            if match:
                max_index = max(max_index, int(match.group(1)))
    return base / f"run_{max_index + 1}"


def run_simulation_with_logging(
    agents: List[BaseAgent],
    engine: PhysicsEngine,
    num_steps: int,
    tenant_writer: csv.writer,
    market_writer: csv.writer,
) -> None:
    """Run simulation and write state to CSV at each timestep."""
    num_tenants = engine.num_tenants

    for step in range(num_steps):
        # Get current prices from agents
        current_prices = np.array(
            [agent.get_price() for agent in agents], dtype=np.float32
        )

        # Run physics step
        result = engine.step(current_prices)
        market_vacancy = result.vacancies / num_tenants

        # Write tenant state to CSV
        tenants = engine.tenants
        for tenant_id in range(num_tenants):
            tenant_writer.writerow([
                step,
                tenant_id,
                tenants[tenant_id, INCOME],
                tenants[tenant_id, CURRENT_RENT],
                int(tenants[tenant_id, LANDLORD_ID]),
                int(tenants[tenant_id, LEASE_TIMER]),
                tenants[tenant_id, BRAND_PREF],
                tenants[tenant_id, COMMUTE_COST],
            ])

        # Write market state to CSV
        for landlord_id, agent in enumerate(agents):
            market_writer.writerow([
                step,
                landlord_id,
                agent.get_price(),
                result.occupancy[landlord_id],
                result.revenue[landlord_id],
                result.moves,
                result.vacancies,
                market_vacancy,
            ])

        # Agents decide next action
        market_mean_price = float(np.mean(current_prices))
        for i, agent in enumerate(agents):
            # Provide extra state to RLAgent before act()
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
    parser = argparse.ArgumentParser(description="Collect simulation data to CSV")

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

    # Auto-increment run directory
    run_dir = _next_run_dir(resolved.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    tenant_csv_path = run_dir / "tenant_history.csv"
    market_csv_path = run_dir / "market_history.csv"
    plots_dir = run_dir / "plots"

    print("=" * 60)
    print("DATA COLLECTION: Full Simulation State Export")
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

    # Initialize physics engine
    engine = PhysicsEngine(config)

    # Randomize starting prices ±10% to create immediate price dispersion
    rng = np.random.default_rng(config.seed)
    initial_prices = config.initial_rent * rng.uniform(0.90, 1.10, config.num_landlords)

    # Create agents
    agents = _create_agents(config, initial_prices, stochastic=args.stochastic)

    print(f"\nAgent types: {[type(a).__name__ for a in agents]}")
    print("\nRunning simulation...")

    # Open CSV files and write headers
    with open(tenant_csv_path, "w", newline="") as tenant_file, \
         open(market_csv_path, "w", newline="") as market_file:

        tenant_writer = csv.writer(tenant_file)
        market_writer = csv.writer(market_file)

        tenant_writer.writerow([
            "timestep", "tenant_id", "income", "current_rent",
            "landlord_id", "lease_timer", "brand_pref", "commute_cost",
        ])
        market_writer.writerow([
            "timestep", "landlord_id", "price", "occupancy",
            "revenue", "moves", "vacancies", "market_vacancy_rate",
        ])

        run_simulation_with_logging(
            agents=agents,
            engine=engine,
            num_steps=config.num_steps,
            tenant_writer=tenant_writer,
            market_writer=market_writer,
        )

    # Report file sizes
    tenant_size = tenant_csv_path.stat().st_size / (1024 * 1024)
    market_size = market_csv_path.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 60)
    print("DATA COLLECTION COMPLETE")
    print("=" * 60)
    run_rel = run_dir.relative_to(_PROJECT_ROOT)
    print(f"\n{run_rel}/")
    print(f"  tenant_history.csv: {tenant_size:.2f} MB "
          f"({config.num_tenants * config.num_steps:,} rows)")
    print(f"  market_history.csv: {market_size:.2f} MB "
          f"({config.num_landlords * config.num_steps:,} rows)")

    # Generate analysis plots + summary stats unless --no-analyze
    if not args.no_analyze:
        print("\nGenerating analysis...")
        generate_report(
            tenant_csv=tenant_csv_path,
            market_csv=market_csv_path,
            output_dir=run_dir,
            plots_dir=plots_dir,
            config=config,
        )
        n_plots = len(list(plots_dir.glob("*.png")))
        print(f"  summary_stats.txt")
        print(f"  plots/: {n_plots} plots")


if __name__ == "__main__":
    main()
