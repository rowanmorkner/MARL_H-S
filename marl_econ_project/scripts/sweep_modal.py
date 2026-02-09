#!/usr/bin/env python3
"""
Modal cloud sweep: grid-search over SimulationConfig + TrainingConfig parameters.

Dispatches each (sim_config, train_config) combination as a parallel Modal job,
trains IPPO, and collects results into a CSV manifest on a persistent Volume.

Usage:
    # One-time setup
    uv pip install modal
    modal setup

    # Run sweep (edit GRID below to configure)
    modal run marl_econ_project/scripts/sweep_modal.py

    # Download results
    modal run marl_econ_project/scripts/download_results.py
"""

import csv
import io
import itertools
from dataclasses import dataclass, field, fields
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Modal infrastructure
# ---------------------------------------------------------------------------

# Persistent volume for saving models + manifest across runs
volume = modal.Volume.from_name("marl-sweep-results", create_if_missing=True)

# Container image: Debian + Python 3.12 + all deps + local src package
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pettingzoo>=1.24.0",
        "torch>=2.0.0",
        "gymnasium>=0.29.0",
        "stable-baselines3>=2.0.0",
        "supersuit>=3.9.0",
    )
    # Mount the local src/ package into the container so imports work
    .add_local_python_source("src")
)

app = modal.App("marl-sweep", image=image)

# CSV manifest column order
MANIFEST_COLUMNS = [
    "run_id",
    # SimulationConfig params
    "num_landlords", "num_tenants", "num_steps",
    "marginal_cost", "moving_cost", "initial_rent",
    "logit_temperature", "seed",
    # TrainingConfig params
    "episodes", "learning_rate", "batch_size",
    # Output metrics
    "model_path", "total_timesteps", "training_time_s",
    "mean_reward_per_step", "total_eval_reward",
]


# ---------------------------------------------------------------------------
# Sweep grid definition
# ---------------------------------------------------------------------------

@dataclass
class SweepGrid:
    """
    Parameter lists for grid search.

    Each field holds a list of values to sweep. The Cartesian product of all
    lists defines the full set of runs.
    """
    # SimulationConfig params
    num_landlords: list[int] = field(default_factory=lambda: [3, 5, 10])
    num_tenants: list[int] = field(default_factory=lambda: [500, 1000])
    num_steps: list[int] = field(default_factory=lambda: [120])
    marginal_cost: list[float] = field(default_factory=lambda: [200.0, 350.0, 500.0])
    moving_cost: list[float] = field(default_factory=lambda: [1500.0])
    initial_rent: list[float] = field(default_factory=lambda: [1000.0])
    logit_temperature: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    seed: list[int] = field(default_factory=lambda: [42, 123, 456])

    # TrainingConfig params
    episodes: list[int] = field(default_factory=lambda: [200, 500])
    learning_rate: list[float] = field(default_factory=lambda: [1e-4, 3e-4])
    batch_size: list[int] = field(default_factory=lambda: [64])


# Keys that belong to SimulationConfig vs TrainingConfig
_SIM_KEYS = {
    "num_landlords", "num_tenants", "num_steps",
    "marginal_cost", "moving_cost", "initial_rent",
    "logit_temperature", "seed",
}
_TRAIN_KEYS = {"episodes", "learning_rate", "batch_size"}


def generate_sweep_combinations(grid: SweepGrid) -> list[dict]:
    """
    Expand a SweepGrid into a list of flat param dicts (one per run).

    Returns list of dicts where each dict contains all param keys with
    a single value (not a list).
    """
    # Collect (key, values_list) pairs in field order
    keys = []
    value_lists = []
    for f in fields(grid):
        keys.append(f.name)
        value_lists.append(getattr(grid, f.name))

    # Cartesian product
    combos = []
    for values in itertools.product(*value_lists):
        combos.append(dict(zip(keys, values)))
    return combos


# ---------------------------------------------------------------------------
# Remote training function (runs on Modal)
# ---------------------------------------------------------------------------

@app.function(
    volumes={"/results": volume},
    timeout=3600,       # 1 hour max per run
    cpu=2.0,
    memory=4096,        # 4 GB RAM
)
def train_single_run(run_id: int, params: dict) -> dict:
    """
    Train a single IPPO configuration on Modal and save to the Volume.

    Args:
        run_id: Sequential run identifier.
        params: Flat dict of sim + training params.

    Returns:
        Dict with all params + output metrics (one CSV row).
    """
    from src.config import SimulationConfig
    from src.training import TrainingConfig, train_ippo

    # Split params into sim vs training kwargs
    sim_kwargs = {k: v for k, v in params.items() if k in _SIM_KEYS}
    train_kwargs = {k: v for k, v in params.items() if k in _TRAIN_KEYS}

    sim_config = SimulationConfig(**sim_kwargs)
    train_config = TrainingConfig(**train_kwargs)

    # Save model into the Volume at /results/run_XXXX/
    save_dir = Path(f"/results/run_{run_id:04d}")

    metrics = train_ippo(
        sim_config=sim_config,
        train_config=train_config,
        save_dir=save_dir,
        verbose=0,
    )

    # Commit volume so files persist
    volume.commit()

    # Build row dict: run_id + all params + metrics
    row = {"run_id": run_id}
    row.update(params)
    row.update(metrics)
    return row


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    """Dispatch grid-search sweep and write CSV manifest."""
    grid = SweepGrid()
    combos = generate_sweep_combinations(grid)

    print("=" * 60)
    print("MODAL SWEEP: IPPO Grid Search")
    print("=" * 60)
    print(f"\nTotal combinations: {len(combos)}")
    print(f"Grid summary:")
    for f in fields(grid):
        vals = getattr(grid, f.name)
        print(f"  {f.name}: {vals}")
    print()

    # Dispatch all runs in parallel via .starmap()
    # starmap takes an iterable of argument tuples
    run_args = [(i, combo) for i, combo in enumerate(combos)]
    results = list(train_single_run.starmap(run_args))

    # Filter out any failed runs (None)
    completed = [r for r in results if r is not None]
    print(f"\nCompleted: {len(completed)}/{len(combos)} runs")

    # Write manifest CSV to Volume
    manifest_buf = io.StringIO()
    writer = csv.DictWriter(manifest_buf, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in completed:
        writer.writerow(row)

    manifest_csv = manifest_buf.getvalue()

    # Save to Volume
    with volume.batch_upload() as batch:
        batch.put_file(
            io.BytesIO(manifest_csv.encode("utf-8")),
            "/sweep_manifest.csv",
        )
    volume.commit()

    # Also save locally
    local_path = Path("sweep_manifest.csv")
    local_path.write_text(manifest_csv)

    print(f"\nManifest saved to Volume at /sweep_manifest.csv")
    print(f"Manifest saved locally to {local_path}")
    print(f"\nTo download models: modal run marl_econ_project/scripts/download_results.py")
