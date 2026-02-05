#!/usr/bin/env python3
"""
Sanity Check Script for Phase 2 - Dumb Agents Validation.

Runs a multi-agent simulation for 120 steps (10 years) and verifies:
1. No runaway prices (stays within reasonable bounds)
2. No mass vacancy (< 20% vacancy rate)
3. Occupancy converges toward ~93% (7% natural vacancy)
4. Revenue is positive for all landlords

Usage:
    python scripts/sanity_check.py
"""

import numpy as np
from typing import List, Tuple
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.physics.engine import PhysicsEngine
from src.agents import OccupancyRuleAgent, RandomAgent, FixedPriceAgent, BaseAgent


# =============================================================================
# SIMULATION PARAMETERS
# =============================================================================
NUM_TENANTS: int = 1000
NUM_LANDLORDS: int = 5
NUM_STEPS: int = 120  # 10 years of monthly data
# $1000 is affordable for ~88% of tenants (need income > $30k)
# This prevents mass homelessness at simulation start
STARTING_PRICE: float = 1000.0
SEED: int = 42

# Validation thresholds
MAX_VACANCY_RATE: float = 0.20  # Fail if vacancy > 20%
MIN_PRICE: float = 500.0
MAX_PRICE: float = 5000.0


def run_simulation(
    agents: List[BaseAgent],
    engine: PhysicsEngine,
    num_steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run simulation with the given agents.

    Args:
        agents: List of agents (one per landlord)
        engine: Physics engine instance
        num_steps: Number of simulation steps

    Returns:
        prices: (num_steps, num_landlords) price history
        occupancies: (num_steps, num_landlords) occupancy history
        revenues: (num_steps, num_landlords) revenue history
        vacancies: (num_steps,) vacancy count history
    """
    num_landlords = len(agents)

    # Preallocate history arrays
    prices = np.zeros((num_steps, num_landlords), dtype=np.float32)
    occupancies = np.zeros((num_steps, num_landlords), dtype=np.float32)
    revenues = np.zeros((num_steps, num_landlords), dtype=np.float32)
    vacancies = np.zeros(num_steps, dtype=np.int32)

    for step in range(num_steps):
        # Get current prices from agents
        current_prices = np.array(
            [agent.get_price() for agent in agents], dtype=np.float32
        )

        # Run physics step
        result = engine.step(current_prices)

        # Record metrics
        prices[step] = current_prices
        occupancies[step] = result.occupancy
        revenues[step] = result.revenue
        vacancies[step] = result.vacancies

        # Market vacancy rate for agent decisions
        market_vacancy = result.vacancies / engine.num_tenants

        # Each agent decides next action based on their metrics
        for i, agent in enumerate(agents):
            action = agent.act(
                occupancy=result.occupancy[i],
                revenue=result.revenue[i],
                market_vacancy=market_vacancy,
            )
            agent.apply_action(action)

    return prices, occupancies, revenues, vacancies


def validate_results(
    prices: np.ndarray,
    occupancies: np.ndarray,
    revenues: np.ndarray,
    vacancies: np.ndarray,
    num_tenants: int,
) -> bool:
    """
    Validate simulation results against sanity checks.

    Returns True if all checks pass, False otherwise.
    """
    all_passed = True

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    # Check 1: Price bounds
    min_price_observed = prices.min()
    max_price_observed = prices.max()
    price_check = (min_price_observed >= MIN_PRICE) and (max_price_observed <= MAX_PRICE)
    status = "✓ PASS" if price_check else "✗ FAIL"
    print(f"\n{status}: Price bounds [{MIN_PRICE}, {MAX_PRICE}]")
    print(f"    Observed range: [{min_price_observed:.2f}, {max_price_observed:.2f}]")
    all_passed &= price_check

    # Check 2: Vacancy rate
    vacancy_rates = vacancies / num_tenants
    max_vacancy_observed = vacancy_rates.max()
    vacancy_check = max_vacancy_observed < MAX_VACANCY_RATE
    status = "✓ PASS" if vacancy_check else "✗ FAIL"
    print(f"\n{status}: Max vacancy rate < {MAX_VACANCY_RATE:.0%}")
    print(f"    Max observed: {max_vacancy_observed:.2%}")
    all_passed &= vacancy_check

    # Check 3: Occupancy convergence (check last 12 months)
    final_occupancies = occupancies[-12:].mean(axis=0)
    total_final_occupancy = final_occupancies.sum()
    target_occupancy = 0.93
    occupancy_check = total_final_occupancy > 0.85  # Allow some variance
    status = "✓ PASS" if occupancy_check else "✗ FAIL"
    print(f"\n{status}: Total occupancy > 85%")
    print(f"    Final 12-month avg: {total_final_occupancy:.2%}")
    all_passed &= occupancy_check

    # Check 4: Revenue positive
    revenue_check = revenues.min() >= 0
    status = "✓ PASS" if revenue_check else "✗ FAIL"
    print(f"\n{status}: All revenues non-negative")
    print(f"    Min revenue observed: ${revenues.min():,.2f}")
    all_passed &= revenue_check

    # Additional info: Final equilibrium state
    print("\n" + "-" * 60)
    print("FINAL EQUILIBRIUM STATE (last month)")
    print("-" * 60)
    for i in range(prices.shape[1]):
        print(
            f"  Landlord {i}: "
            f"Price=${prices[-1, i]:,.2f}, "
            f"Occupancy={occupancies[-1, i]:.2%}, "
            f"Revenue=${revenues[-1, i]:,.2f}"
        )

    print("\n" + "=" * 60)
    overall = "ALL CHECKS PASSED ✓" if all_passed else "SOME CHECKS FAILED ✗"
    print(f"OVERALL: {overall}")
    print("=" * 60)

    return all_passed


def print_trajectory(
    prices: np.ndarray,
    occupancies: np.ndarray,
    revenues: np.ndarray,
    vacancies: np.ndarray,
    sample_interval: int = 12,
) -> None:
    """Print sampled trajectory (every sample_interval months)."""
    print("\n" + "=" * 60)
    print("PRICE/OCCUPANCY TRAJECTORY (sampled every 12 months)")
    print("=" * 60)

    num_steps = prices.shape[0]
    num_landlords = prices.shape[1]

    # Header
    header = "Month | " + " | ".join([f"L{i} Price" for i in range(num_landlords)])
    header += " | Total Occ"
    print(header)
    print("-" * len(header))

    for step in range(0, num_steps, sample_interval):
        row = f"{step:5d} | "
        row += " | ".join([f"${prices[step, i]:7.0f}" for i in range(num_landlords)])
        row += f" | {occupancies[step].sum():8.2%}"
        print(row)


def main():
    """Run the sanity check simulation."""
    print("=" * 60)
    print("PHASE 2: DUMB AGENTS SANITY CHECK")
    print("=" * 60)
    print(f"\nParameters:")
    print(f"  Tenants: {NUM_TENANTS}")
    print(f"  Landlords: {NUM_LANDLORDS}")
    print(f"  Steps: {NUM_STEPS} months ({NUM_STEPS // 12} years)")
    print(f"  Starting price: ${STARTING_PRICE:,.2f}")
    print(f"  Seed: {SEED}")

    # Initialize physics engine
    engine = PhysicsEngine(
        num_tenants=NUM_TENANTS,
        num_landlords=NUM_LANDLORDS,
        seed=SEED,
        initial_price=STARTING_PRICE,
    )

    # Create agents (all OccupancyRuleAgents for equilibrium test)
    agents = [
        OccupancyRuleAgent(
            landlord_id=i,
            initial_price=STARTING_PRICE,
            target_occupancy=0.93,
            num_landlords=NUM_LANDLORDS,
        )
        for i in range(NUM_LANDLORDS)
    ]

    print(f"\nAgent types: {[type(a).__name__ for a in agents]}")

    # Run simulation
    print("\nRunning simulation...")
    prices, occupancies, revenues, vacancies = run_simulation(
        agents=agents,
        engine=engine,
        num_steps=NUM_STEPS,
    )

    # Print trajectory
    print_trajectory(prices, occupancies, revenues, vacancies)

    # Validate
    passed = validate_results(
        prices=prices,
        occupancies=occupancies,
        revenues=revenues,
        vacancies=vacancies,
        num_tenants=NUM_TENANTS,
    )

    # Also run quick tests with other agent types
    print("\n" + "=" * 60)
    print("ADDITIONAL TESTS: Other Agent Types")
    print("=" * 60)

    # Test RandomAgent
    engine.reset(seed=SEED)
    random_agents = [
        RandomAgent(landlord_id=i, initial_price=STARTING_PRICE, seed=SEED + i)
        for i in range(NUM_LANDLORDS)
    ]
    print("\nRunning RandomAgent test (24 months)...")
    r_prices, r_occ, _, _ = run_simulation(random_agents, engine, 24)
    print(f"  Final price range: [{r_prices[-1].min():.0f}, {r_prices[-1].max():.0f}]")
    print(f"  Final total occupancy: {r_occ[-1].sum():.2%}")

    # Test FixedPriceAgent
    engine.reset(seed=SEED)
    fixed_agents = [
        FixedPriceAgent(landlord_id=i, initial_price=STARTING_PRICE)
        for i in range(NUM_LANDLORDS)
    ]
    print("\nRunning FixedPriceAgent test (24 months)...")
    f_prices, f_occ, _, _ = run_simulation(fixed_agents, engine, 24)
    print(f"  Final prices: {f_prices[-1]}")
    print(f"  Final total occupancy: {f_occ[-1].sum():.2%}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
