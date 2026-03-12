#!/usr/bin/env python3
"""
Episode-Length Sweep — train across episode counts and landlord counts,
then evaluate each model at multiple starting rents.

Sweep matrix:
  Episodes:   500, 1000, 2000, 5000, 10000
  Landlords:  5, 7, 10, 20
  Rents:      1000, 2000, 3000

For each (episodes, landlords) pair, trains a model. Then for each rent,
runs collect_data.py using a symlink so data lands in a uniquely named
directory.

Output layout:
  models/sweep_ep_{E}_ll_{L}/ippo_model.zip
  models/sweep_ep_{E}_ll_{L}_rent_{R}/ippo_model.zip  (symlink)

  data/sweep_ep_{E}_ll_{L}_rent_{R}/run_1/
    tenant_history.csv, market_history.csv, summary_stats.txt, plots/

  tb_logs/sweep/  (TensorBoard logs for all training runs)

Usage:
    uv run python scripts/sweep_episodes.py             # full sweep
    uv run python scripts/sweep_episodes.py --dry-run   # print commands without running
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_TB_DIR = _PROJECT_ROOT / "tb_logs" / "sweep"

EPISODE_COUNTS = [500, 1_000, 2_000, 5_000, 10_000]
LANDLORD_COUNTS = [5, 7, 10, 20]
INITIAL_RENTS = [1000, 2000, 3000]


def _run_tag(episodes: int, landlords: int) -> str:
    """Canonical name for an (episodes, landlords) training run."""
    return f"sweep_ep_{episodes}_ll_{landlords}"


def _run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    """Run a subprocess command, printing it first."""
    print(f"\n  $ {' '.join(cmd)}")
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=_PROJECT_ROOT)
    if result.returncode != 0:
        print(f"\n*** Command failed (exit {result.returncode}). Aborting sweep. ***")
        sys.exit(result.returncode)


def _ensure_rent_symlink(model_zip: Path, tag: str, rent: int) -> Path:
    """Create models/{tag}_rent_{R}/ippo_model.zip → real model.

    Returns the symlink path (collect_data.py infers run_name from parent dir).
    """
    link_dir = _PROJECT_ROOT / "models" / f"{tag}_rent_{rent}"
    link_dir.mkdir(parents=True, exist_ok=True)
    link_path = link_dir / "ippo_model.zip"
    if not link_path.exists():
        link_path.symlink_to(model_zip.resolve())
    return link_path


def main():
    parser = argparse.ArgumentParser(description="Sweep episode lengths + landlord counts")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing them",
    )
    parser.add_argument(
        "--num-envs", type=int, default=8,
        help="Number of parallel env copies for training (default: 8)",
    )
    args = parser.parse_args()

    total_trains = len(EPISODE_COUNTS) * len(LANDLORD_COUNTS)
    total_collects = total_trains * len(INITIAL_RENTS)

    print("=" * 60)
    print("EPISODE / LANDLORD SWEEP")
    print("=" * 60)
    print(f"\nEpisode counts:  {EPISODE_COUNTS}")
    print(f"Landlord counts: {LANDLORD_COUNTS}")
    print(f"Initial rents:   {INITIAL_RENTS}")
    print(f"Total training runs:    {total_trains}")
    print(f"Total data collections: {total_collects}")
    print(f"TensorBoard dir: tb_logs/sweep/")

    sweep_start = time.time()
    run_num = 0

    for episodes in EPISODE_COUNTS:
        for landlords in LANDLORD_COUNTS:
            run_num += 1
            tag = _run_tag(episodes, landlords)
            save_dir = _PROJECT_ROOT / "models" / tag
            model_zip = save_dir / "ippo_model.zip"

            print(f"\n{'=' * 60}")
            print(f"[{run_num}/{total_trains}] Episodes: {episodes:,}  "
                  f"Landlords: {landlords}")
            print(f"{'=' * 60}")

            # --- Train ---
            if model_zip.exists() and not args.dry_run:
                print(f"  Model already exists at {model_zip}, skipping training.")
            else:
                step_start = time.time()
                _run_cmd([
                    "uv", "run", "python", "scripts/train_ippo.py",
                    "--episodes", str(episodes),
                    "--num-landlords", str(landlords),
                    "--save-dir", str(save_dir),
                    "--tensorboard", str(_TB_DIR),
                    "--num-envs", str(args.num_envs),
                ], dry_run=args.dry_run)
                if not args.dry_run:
                    print(f"  Training took {time.time() - step_start:.1f}s")

            # --- Collect data (sequential) ---
            print(f"\n  Collecting data (rents: {INITIAL_RENTS})...")
            step_start = time.time()
            for rent in INITIAL_RENTS:
                data_dir = _PROJECT_ROOT / "data" / f"{tag}_rent_{rent}"
                if not args.dry_run and (data_dir / "run_1").exists():
                    print(f"  Data already exists at {data_dir}, skipping.")
                    continue
                if args.dry_run:
                    link_path = _PROJECT_ROOT / "models" / f"{tag}_rent_{rent}" / "ippo_model.zip"
                else:
                    link_path = _ensure_rent_symlink(model_zip, tag, rent)
                _run_cmd([
                    "uv", "run", "python", "scripts/collect_data.py",
                    "--model", str(link_path),
                    "--initial-rent", str(rent),
                    "--num-landlords", str(landlords),
                ], dry_run=args.dry_run)
            if not args.dry_run:
                print(f"  Data collection took {time.time() - step_start:.1f}s")

    elapsed = time.time() - sweep_start
    print(f"\n{'=' * 60}")
    print(f"SWEEP COMPLETE — {elapsed:.0f}s total")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
