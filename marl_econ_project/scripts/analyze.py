#!/usr/bin/env python3
"""
Standalone post-simulation analysis script.

Generates plots and summary statistics from existing simulation CSV files.

Usage:
    python scripts/analyze.py data/raw/experiment1_tenant.csv data/raw/experiment1_market.csv
    python scripts/analyze.py data/raw/experiment1_tenant.csv data/raw/experiment1_market.csv -o ./my_analysis/
    python scripts/analyze.py data/raw/experiment1_tenant.csv data/raw/experiment1_market.csv --marginal-cost 400
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.analysis.report import generate_report
from src.config import SimulationConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate analysis plots from simulation CSV output.",
    )
    parser.add_argument("tenant_csv", type=Path, help="Path to tenant history CSV")
    parser.add_argument("market_csv", type=Path, help="Path to market history CSV")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="Output directory for PNGs (default: <tenant_csv_dir>/<name>_analysis/)",
    )
    parser.add_argument(
        "--marginal-cost", type=float, default=350.0,
        help="Marginal cost per unit (default: 350)",
    )
    parser.add_argument(
        "--initial-rent", type=float, default=1000.0,
        help="Initial rent for affordability threshold line (default: 1000)",
    )
    parser.add_argument(
        "--affordability-ratio", type=float, default=0.40,
        help="Max rent-to-income ratio (default: 0.40)",
    )

    args = parser.parse_args()

    # Validate input files
    if not args.tenant_csv.exists():
        print(f"Error: {args.tenant_csv} not found")
        sys.exit(1)
    if not args.market_csv.exists():
        print(f"Error: {args.market_csv} not found")
        sys.exit(1)

    # Default output dir: sibling to tenant CSV named <basename>_analysis
    if args.output_dir is None:
        # e.g. experiment1_tenant.csv → experiment1_analysis/
        stem = args.tenant_csv.stem.replace("_tenant", "")
        args.output_dir = args.tenant_csv.parent / f"{stem}_analysis"

    # Build a config with CLI-provided economic params
    config = SimulationConfig(
        marginal_cost=args.marginal_cost,
        initial_rent=args.initial_rent,
        affordability_ratio=args.affordability_ratio,
    )

    print(f"Loading: {args.tenant_csv}")
    print(f"Loading: {args.market_csv}")
    print(f"Output:  {args.output_dir}/")

    out = generate_report(
        tenant_csv=args.tenant_csv,
        market_csv=args.market_csv,
        output_dir=args.output_dir,
        config=config,
    )

    n_plots = len(list(out.glob("*.png")))
    print(f"\nGenerated {n_plots} plots + summary_stats.txt in {out}/")


if __name__ == "__main__":
    main()
