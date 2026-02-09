#!/usr/bin/env python3
"""
Download sweep results (manifest + models) from the Modal Volume to local disk.

Usage:
    # Download manifest only
    modal run marl_econ_project/scripts/download_results.py

    # Download manifest + all model files
    modal run marl_econ_project/scripts/download_results.py --include-models

    # Download to custom directory
    modal run marl_econ_project/scripts/download_results.py --output-dir ./my_results
"""

import argparse
from pathlib import Path

import modal

# Reference the same Volume used by the sweep script
volume = modal.Volume.from_name("marl-sweep-results")

app = modal.App("marl-download")


@app.local_entrypoint()
def main(
    output_dir: str = "sweep_results",
    include_models: bool = False,
):
    """Download sweep manifest and optionally model files from Modal Volume."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DOWNLOAD: Sweep Results from Modal Volume")
    print("=" * 60)

    # List all files on the volume
    entries = list(volume.listdir("/"))

    # Download manifest CSV
    manifest_found = False
    for entry in entries:
        if entry.path == "/sweep_manifest.csv" or entry.path == "sweep_manifest.csv":
            manifest_found = True
            break

    if manifest_found:
        # Read manifest from volume
        data = b""
        for chunk in volume.read_file("sweep_manifest.csv"):
            data += chunk
        manifest_path = output / "sweep_manifest.csv"
        manifest_path.write_bytes(data)
        # Count rows (minus header)
        n_rows = data.decode("utf-8").strip().count("\n")
        print(f"\nManifest: {manifest_path} ({n_rows} runs)")
    else:
        print("\nNo sweep_manifest.csv found on Volume. Run a sweep first.")
        return

    if not include_models:
        print(f"\nSkipping model downloads (use --include-models to include them)")
        return

    # Download model directories (run_XXXX/)
    print("\nDownloading model files...")
    downloaded = 0

    # Walk the volume for run directories
    for entry in entries:
        name = entry.path.strip("/")
        if not name.startswith("run_"):
            continue

        # List files inside this run directory
        run_entries = list(volume.listdir(name))
        for file_entry in run_entries:
            file_path = file_entry.path.strip("/")
            local_file = output / file_path
            local_file.parent.mkdir(parents=True, exist_ok=True)

            data = b""
            for chunk in volume.read_file(file_path):
                data += chunk
            local_file.write_bytes(data)
            downloaded += 1

    print(f"Downloaded {downloaded} files to {output}/")
    print("\nDone!")
