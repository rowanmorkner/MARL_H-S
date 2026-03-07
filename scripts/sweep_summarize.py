#!/usr/bin/env python3
"""
Collect sweep results from individual job outputs into a summary CSV + table.

Called by the GitHub Actions sweep workflow after all jobs complete.
Reads summary.json from each job's artifact directory.

Usage:
    uv run python scripts/sweep_summarize.py --results-dir results/sweep_artifacts
"""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Summarize sweep results")
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Directory containing per-job subdirs with summary.json")
    args = parser.parse_args()

    results_dir = args.results_dir
    results: list[dict] = []

    # Collect all summary.json files
    for summary_path in sorted(results_dir.rglob("summary.json")):
        with open(summary_path) as f:
            results.append(json.load(f))

    if not results:
        print(f"No summary.json files found in {results_dir}")
        return

    print(f"Collected {len(results)} results\n")

    # Print table
    header = (
        f"{'Config':<32} {'N':>3} {'Comply':>7} {'Price':>8} {'Hub Rew':>8} "
        f"{'PriceCV':>8} {'Vacancy':>8} {'Conv':>5} {'Time':>6}"
    )
    print(header)
    print("-" * len(header))

    for r in sorted(results, key=lambda x: (x["num_landlords"], -x["compliance_rate"])):
        conv = "Y" if r["converged"] else "N"
        total_time = r.get("control_time_s", 0) + r.get("treatment_time_s", 0)
        mins = total_time / 60
        print(
            f"{r['label']:<32} {r['num_landlords']:>3} {r['compliance_rate']:>7.3f} "
            f"${r['mean_price']:>7.0f} {r['hub_mean_reward']:>8.4f} "
            f"{r['price_cv']:>8.4f} {r['vacancy_rate']:>8.4f} "
            f"{conv:>5} {mins:>5.1f}m"
        )

    print()

    # Write CSV
    csv_path = results_dir / "summary.csv"
    fields = [
        "label", "num_landlords", "variant", "bonus", "info_adv",
        "compliance_rate", "mean_price", "hub_mean_reward",
        "price_cv", "vacancy_rate", "hhi",
        "converged", "epochs_run", "control_time_s", "treatment_time_s",
        "experiment_id",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"Summary CSV: {csv_path}")

    # Write combined manifest
    manifest = {
        "num_configs": len(results),
        "results": results,
    }
    manifest_path = results_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
