"""
Benchmark script to verify physics engine performance.

Run with: python scripts/benchmark.py

Target: Handle millions of steps efficiently for RL training.
"""

import time
from pathlib import Path

import numpy as np

from src.physics.engine import PhysicsEngine


def benchmark_step_throughput(
    num_tenants: int,
    num_landlords: int,
    num_steps: int,
    warmup_steps: int = 100
) -> dict:
    """
    Benchmark the step function throughput.

    Args:
        num_tenants: Number of tenants in simulation
        num_landlords: Number of landlords
        num_steps: Number of steps to benchmark
        warmup_steps: Warmup steps before timing

    Returns:
        Dict with timing statistics
    """
    engine = PhysicsEngine(num_tenants, num_landlords, seed=42)
    prices = np.random.uniform(1000, 2000, num_landlords).astype(np.float32)

    # Warmup (JIT compilation, cache warming)
    for _ in range(warmup_steps):
        engine.step(prices)

    # Benchmark
    start = time.perf_counter()
    for _ in range(num_steps):
        engine.step(prices)
    elapsed = time.perf_counter() - start

    steps_per_sec = num_steps / elapsed
    us_per_step = (elapsed / num_steps) * 1_000_000

    return {
        "num_tenants": num_tenants,
        "num_landlords": num_landlords,
        "num_steps": num_steps,
        "total_time_sec": elapsed,
        "steps_per_sec": steps_per_sec,
        "us_per_step": us_per_step
    }


def main():
    print("=" * 60)
    print("Physics Engine Benchmark")
    print("=" * 60)

    # Test configurations
    configs = [
        # (tenants, landlords, steps)
        (100, 2, 10000),      # Small: quick iteration
        (1000, 5, 10000),     # Medium: typical training
        (10000, 10, 5000),    # Large: stress test
        (100000, 20, 1000),   # Very large: scalability
    ]

    print(f"\n{'Tenants':>10} {'Landlords':>10} {'Steps':>10} {'Time (s)':>10} {'Steps/s':>12} {'μs/step':>10}")
    print("-" * 70)

    for num_tenants, num_landlords, num_steps in configs:
        result = benchmark_step_throughput(num_tenants, num_landlords, num_steps)
        print(
            f"{result['num_tenants']:>10} "
            f"{result['num_landlords']:>10} "
            f"{result['num_steps']:>10} "
            f"{result['total_time_sec']:>10.3f} "
            f"{result['steps_per_sec']:>12.0f} "
            f"{result['us_per_step']:>10.1f}"
        )

    # Memory footprint test
    print("\n" + "=" * 60)
    print("Memory Footprint Test")
    print("=" * 60)

    for num_tenants in [1000, 10000, 100000]:
        engine = PhysicsEngine(num_tenants, 10, seed=42)
        # Tenant matrix memory (float32 = 4 bytes)
        matrix_bytes = engine.tenants.nbytes
        total_kb = matrix_bytes / 1024
        print(f"{num_tenants:>10} tenants: {total_kb:>8.1f} KB tenant matrix")

    print("\n" + "=" * 60)
    print("Training Simulation (1M steps estimate)")
    print("=" * 60)

    # Estimate time for 1M training steps
    result = benchmark_step_throughput(1000, 5, 5000)
    estimated_1m_time = 1_000_000 / result['steps_per_sec']
    print(f"Estimated time for 1M steps: {estimated_1m_time:.1f} seconds ({estimated_1m_time/60:.1f} minutes)")


if __name__ == "__main__":
    main()
