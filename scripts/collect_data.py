#!/usr/bin/env python3
"""
Data Collection Script - Export full simulation state to CSV.

Outputs:
  - tenant_history.csv: Full tenant matrix at every timestep
  - market_history.csv: Per-landlord metrics (price, occupancy, revenue) per timestep

Usage:
    python scripts/collect_data.py [--output-dir OUTPUT_DIR] [--steps STEPS]
"""

import argparse
import csv
from pathlib import Path
from typing import List

import numpy as np

# Default output location (relative to project root)
_PROJECT_ROOT = Path(__file__).parent.parent

from src.physics.engine import PhysicsEngine
from src.physics.constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST
)
from src.agents import OccupancyRuleAgent, RandomAgent, RLAgent, BaseAgent
from src.analysis.report import generate_report
from src.config import SimulationConfig


# =============================================================================
# SIMULATION PARAMETERS
# =============================================================================
DEFAULT_NUM_TENANTS: int = 1000
DEFAULT_NUM_LANDLORDS: int = 5
DEFAULT_NUM_STEPS: int = 120
# $1000 is affordable for ~88% of tenants (need income > $30k)
DEFAULT_STARTING_PRICE: float = 1000.0
DEFAULT_SEED: int = 42


def run_simulation_with_logging(
    agents: List[BaseAgent],
    engine: PhysicsEngine,
    num_steps: int,
    tenant_writer: csv.writer,
    market_writer: csv.writer,
) -> None:
    """
    Run simulation and write state to CSV at each timestep.

    Args:
        agents: List of agents (one per landlord)
        engine: Physics engine instance
        num_steps: Number of simulation steps
        tenant_writer: CSV writer for tenant data
        market_writer: CSV writer for market data
    """
    num_tenants = engine.num_tenants

    for step in range(num_steps):
        # Get current prices from agents
        current_prices = np.array(
            [agent.get_price() for agent in agents], dtype=np.float32
        )

        # Run physics step
        result = engine.step(current_prices)

        # Market vacancy rate for agent decisions
        market_vacancy = result.vacancies / num_tenants

        # =================================================================
        # Write tenant state to CSV
        # =================================================================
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

        # =================================================================
        # Write market state to CSV
        # =================================================================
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

        # =================================================================
        # Agents decide next action
        # =================================================================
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


def main():
    parser = argparse.ArgumentParser(description="Collect simulation data to CSV")
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=_PROJECT_ROOT / "data",
        help="Output directory for CSV files",
    )
    parser.add_argument(
        "--steps", "-s",
        type=int,
        default=DEFAULT_NUM_STEPS,
        help=f"Number of simulation steps (default: {DEFAULT_NUM_STEPS})",
    )
    parser.add_argument(
        "--tenants", "-t",
        type=int,
        default=DEFAULT_NUM_TENANTS,
        help=f"Number of tenants (default: {DEFAULT_NUM_TENANTS})",
    )
    parser.add_argument(
        "--landlords", "-l",
        type=int,
        default=DEFAULT_NUM_LANDLORDS,
        help=f"Number of landlords (default: {DEFAULT_NUM_LANDLORDS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--price",
        type=float,
        default=DEFAULT_STARTING_PRICE,
        help=f"Starting price (default: {DEFAULT_STARTING_PRICE})",
    )
    parser.add_argument(
        "--agent-type",
        type=str,
        default="OccupancyRuleAgent",
        choices=["OccupancyRuleAgent", "RLAgent", "RandomAgent"],
        help="Agent type to use (default: OccupancyRuleAgent)",
    )
    parser.add_argument(
        "--excess-supply",
        type=float,
        default=0.05,
        help="Excess supply ratio: total units = tenants * (1 + ratio) (default: 0.05)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="",
        help="Path to trained SB3 model (.zip) for RLAgent",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic (sampling) inference for RLAgent instead of deterministic argmax",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        help="Skip generating analysis plots after simulation",
    )
    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tenant_csv_path = args.output_dir / "tenant_history.csv"
    market_csv_path = args.output_dir / "market_history.csv"

    # Build config from CLI args
    config = SimulationConfig(
        num_tenants=args.tenants,
        num_landlords=args.landlords,
        num_steps=args.steps,
        initial_rent=args.price,
        seed=args.seed,
        agent_type=args.agent_type,
        rl_model_path=args.model_path,
        excess_supply_ratio=args.excess_supply,
    )

    print("=" * 60)
    print("DATA COLLECTION: Full Simulation State Export")
    print("=" * 60)
    print(f"\nParameters:")
    print(f"  Tenants: {args.tenants}")
    print(f"  Landlords: {args.landlords}")
    print(f"  Excess supply: {config.excess_supply_ratio:.0%} "
          f"({config.units_per_landlord} units/landlord, "
          f"{config.total_units} total)")
    print(f"  Steps: {args.steps} months ({args.steps // 12} years)")
    print(f"  Starting price: ${args.price:,.2f}")
    print(f"  Seed: {args.seed}")
    print(f"  Agent type: {args.agent_type}")
    if args.agent_type == "RLAgent":
        print(f"  Model path: {args.model_path}")
    print(f"\nOutput files:")
    print(f"  {tenant_csv_path}")
    print(f"  {market_csv_path}")

    # Initialize physics engine with config
    engine = PhysicsEngine(config=config)

    # Randomize starting prices ±10% to match training env and create
    # immediate price dispersion (identical prices → identical obs → flatline)
    rng = np.random.default_rng(config.seed)
    initial_prices = config.initial_rent * rng.uniform(0.90, 1.10, config.num_landlords)

    # Create agents via factory
    agents: List[BaseAgent] = []
    for i in range(config.num_landlords):
        if config.agent_type == "RLAgent":
            agents.append(RLAgent(
                landlord_id=i,
                initial_price=initial_prices[i],
                model_path=config.rl_model_path,
                num_tenants=config.num_tenants,
                num_landlords=config.num_landlords,
                deterministic=not args.stochastic,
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

    print(f"\nAgent types: {[type(a).__name__ for a in agents]}")
    print("\nRunning simulation...")

    # Open CSV files and write headers
    with open(tenant_csv_path, "w", newline="") as tenant_file, \
         open(market_csv_path, "w", newline="") as market_file:

        tenant_writer = csv.writer(tenant_file)
        market_writer = csv.writer(market_file)

        # Write headers
        tenant_writer.writerow([
            "timestep",
            "tenant_id",
            "income",
            "current_rent",
            "landlord_id",
            "lease_timer",
            "brand_pref",
            "commute_cost",
        ])

        market_writer.writerow([
            "timestep",
            "landlord_id",
            "price",
            "occupancy",
            "revenue",
            "moves",
            "vacancies",
            "market_vacancy_rate",
        ])

        # Run simulation
        run_simulation_with_logging(
            agents=agents,
            engine=engine,
            num_steps=args.steps,
            tenant_writer=tenant_writer,
            market_writer=market_writer,
        )

    # Report file sizes
    tenant_size = tenant_csv_path.stat().st_size / (1024 * 1024)
    market_size = market_csv_path.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 60)
    print("DATA COLLECTION COMPLETE")
    print("=" * 60)
    print(f"\nFiles written:")
    print(f"  {tenant_csv_path.name}: {tenant_size:.2f} MB")
    print(f"    ({args.tenants * args.steps:,} rows)")
    print(f"  {market_csv_path.name}: {market_size:.2f} MB")
    print(f"    ({args.landlords * args.steps:,} rows)")

    # Generate analysis plots unless --no-analyze
    if not args.no_analyze:
        print("\nGenerating analysis plots...")
        stem = tenant_csv_path.stem.replace("_history", "")
        analysis_dir = args.output_dir / f"{stem}_analysis"
        generate_report(
            tenant_csv=tenant_csv_path,
            market_csv=market_csv_path,
            output_dir=analysis_dir,
            config=config,
        )
        n_plots = len(list(analysis_dir.glob("*.png")))
        print(f"  {analysis_dir.name}/: {n_plots} plots + summary_stats.txt")


if __name__ == "__main__":
    main()
