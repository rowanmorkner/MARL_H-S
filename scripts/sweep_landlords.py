#!/usr/bin/env python3
"""
Landlord-Count Sweep — trains both Control (IPPO) and Treatment (Hub + landlords)
groups at N = 2, 5, 10, 20 landlords.

This produces the paired training runs needed to compare independent pricing
against hub-and-spoke coordination across market concentrations.

Sweep matrix:
  Conditions: control (IPPO), treatment (two-level Hub)
  Landlords:  2, 5, 10, 20

Output layout:
  models/sweep_ll_{N}_control/ippo_model.zip
  models/sweep_ll_{N}_treatment/
    hub_model.zip, landlord_model.zip, training_log.json, config.json

  tb_logs/sweep_landlords/  (TensorBoard logs for all runs)

Usage:
  uv run python scripts/sweep_landlords.py               # full sweep
  uv run python scripts/sweep_landlords.py --dry-run      # print commands only
  uv run python scripts/sweep_landlords.py --only control  # control group only
  uv run python scripts/sweep_landlords.py --only treatment --landlords 5 10
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"
_TB_DIR = _PROJECT_ROOT / "tb_logs" / "sweep_landlords"

LANDLORD_COUNTS = [2, 5, 10, 20]


def _run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    """Run a subprocess command, printing it first."""
    print(f"\n  $ {' '.join(cmd)}")
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=_PROJECT_ROOT)
    if result.returncode != 0:
        print(f"\n*** Command failed (exit {result.returncode}). Aborting sweep. ***")
        sys.exit(result.returncode)


def _train_control(
    n_landlords: int,
    episodes: int,
    num_envs: int,
    dry_run: bool,
) -> None:
    """Train a Control Group (IPPO) model for the given landlord count."""
    tag = f"sweep_ll_{n_landlords}_control"
    save_dir = _MODELS_DIR / tag
    model_zip = save_dir / "ippo_model.zip"

    if model_zip.exists() and not dry_run:
        print(f"  Model already exists at {model_zip}, skipping.")
        return

    _run_cmd([
        "uv", "run", "python", "scripts/train_ippo.py",
        "--episodes", str(episodes),
        "--num-landlords", str(n_landlords),
        "--save-dir", str(save_dir),
        "--tensorboard", str(_TB_DIR),
        "--num-envs", str(num_envs),
    ], dry_run=dry_run)


def _train_treatment(
    n_landlords: int,
    outer_epochs: int,
    landlord_steps: int,
    hub_steps: int,
    num_envs: int,
    dry_run: bool,
) -> None:
    """Train a Treatment Group (two-level Hub + landlords) for the given landlord count."""
    tag = f"sweep_ll_{n_landlords}_treatment"
    save_dir = _MODELS_DIR / tag
    model_zip = save_dir / "hub_model.zip"

    if model_zip.exists() and not dry_run:
        print(f"  Model already exists at {model_zip}, skipping.")
        return

    _run_cmd([
        "uv", "run", "python", "scripts/train_two_level.py",
        "--outer-epochs", str(outer_epochs),
        "--landlord-steps", str(landlord_steps),
        "--hub-steps", str(hub_steps),
        "--num-landlords", str(n_landlords),
        "--save-dir", str(save_dir),
        "--tensorboard", str(_TB_DIR),
        "--num-envs", str(num_envs),
    ], dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(
        description="Sweep landlord counts for Control vs Treatment comparison"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing them",
    )
    parser.add_argument(
        "--only", choices=["control", "treatment"],
        help="Run only one condition (default: both)",
    )
    parser.add_argument(
        "--landlords", type=int, nargs="+", default=LANDLORD_COUNTS,
        help=f"Landlord counts to sweep (default: {LANDLORD_COUNTS})",
    )

    # --- Shared training knobs ---
    parser.add_argument(
        "--episodes", type=int, default=500,
        help="Control group training episodes (default: 500)",
    )
    parser.add_argument(
        "--outer-epochs", type=int, default=15,
        help="Treatment group outer epochs (default: 15)",
    )
    parser.add_argument(
        "--landlord-steps", type=int, default=100_000,
        help="Treatment group landlord steps per epoch (default: 100000)",
    )
    parser.add_argument(
        "--hub-steps", type=int, default=100_000,
        help="Treatment group hub steps per epoch (default: 100000)",
    )
    parser.add_argument(
        "--num-envs", type=int, default=4,
        help="Number of parallel env copies (default: 4)",
    )

    args = parser.parse_args()
    landlord_counts = sorted(args.landlords)
    run_control = args.only in (None, "control")
    run_treatment = args.only in (None, "treatment")

    # Count total runs
    n_control = len(landlord_counts) if run_control else 0
    n_treatment = len(landlord_counts) if run_treatment else 0
    total_runs = n_control + n_treatment

    print("=" * 60)
    print("LANDLORD COUNT SWEEP — CONTROL vs TREATMENT")
    print("=" * 60)
    print(f"\nLandlord counts: {landlord_counts}")
    print(f"Conditions:      {'Control ' if run_control else ''}"
          f"{'Treatment' if run_treatment else ''}")
    print(f"Total runs:      {total_runs}")
    if run_control:
        print(f"\nControl:   {args.episodes} episodes per run")
    if run_treatment:
        print(f"Treatment: {args.outer_epochs} outer epochs, "
              f"{args.landlord_steps:,} landlord steps, "
              f"{args.hub_steps:,} hub steps per epoch")
    print(f"\nTensorBoard: {_TB_DIR}")
    print(f"Models:      {_MODELS_DIR}/sweep_ll_*")

    sweep_start = time.time()
    run_num = 0

    for n in landlord_counts:
        # --- Control Group ---
        if run_control:
            run_num += 1
            print(f"\n{'=' * 60}")
            print(f"[{run_num}/{total_runs}] CONTROL — {n} landlords")
            print(f"{'=' * 60}")

            step_start = time.time()
            _train_control(
                n_landlords=n,
                episodes=args.episodes,
                num_envs=args.num_envs,
                dry_run=args.dry_run,
            )
            if not args.dry_run:
                print(f"  Elapsed: {time.time() - step_start:.1f}s")

        # --- Treatment Group ---
        if run_treatment:
            run_num += 1
            print(f"\n{'=' * 60}")
            print(f"[{run_num}/{total_runs}] TREATMENT — {n} landlords")
            print(f"{'=' * 60}")

            step_start = time.time()
            _train_treatment(
                n_landlords=n,
                outer_epochs=args.outer_epochs,
                landlord_steps=args.landlord_steps,
                hub_steps=args.hub_steps,
                num_envs=args.num_envs,
                dry_run=args.dry_run,
            )
            if not args.dry_run:
                print(f"  Elapsed: {time.time() - step_start:.1f}s")

    elapsed = time.time() - sweep_start
    print(f"\n{'=' * 60}")
    print(f"SWEEP COMPLETE — {elapsed:.0f}s total")
    print(f"{'=' * 60}")
    print(f"\nModels saved to:")
    for n in landlord_counts:
        if run_control:
            print(f"  {_MODELS_DIR}/sweep_ll_{n}_control/")
        if run_treatment:
            print(f"  {_MODELS_DIR}/sweep_ll_{n}_treatment/")
    print(f"\nTensorBoard: uv run tensorboard --logdir {_TB_DIR}")


if __name__ == "__main__":
    main()
