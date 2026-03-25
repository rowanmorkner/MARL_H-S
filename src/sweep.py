"""
Parameter sweep utilities: grid building, labeling, summary output, orchestration.

Provides ``run_sweep()`` which iterates over a Cartesian product of list-valued
config keys, calling ``run_single()`` for each combination.

Supports pause/resume: Ctrl+C prints instructions showing how to set
``sweep_resume`` in CONFIG to pick up where you left off (optionally with
a modified config dict).
"""

import csv
import json
import re
import time
import traceback
from datetime import datetime
from itertools import product
from pathlib import Path

from src.orchestrator import run_single

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Keys that cannot be swept (control flags, not parameters)
NON_SWEEPABLE_KEYS = {"sweep", "hub", "tensorboard", "sweep_resume"}

# Keys only relevant when hub=True
HUB_ONLY_KEYS = {
    "hub_reward_variant", "hub_reward_alpha", "hub_compliance_threshold",
    "hub_compliance_beta", "landlord_compliance_bonus",
    "treatment_mode", "num_adopted",
    "outer_epochs", "landlord_steps", "hub_steps",
    "landlord_rollouts", "hub_rollouts", "hub_lr",
    "treatment_lr", "treatment_batch_size",
    "convergence_window", "reward_var_threshold",
    "compliance_slope_threshold", "price_cv_threshold",
    "hub_arch", "hub_embed_dim", "hub_num_heads",
}

# Short abbreviations for sweep directory naming
KEY_ABBREV = {
    "num_landlords": "nl", "num_tenants": "nt", "marginal_cost": "mc",
    "initial_rent": "ir", "num_steps": "ns", "seed": "s",
    "hub_reward_variant": "rv", "treatment_mode": "tm", "num_adopted": "na",
    "outer_epochs": "oe", "control_episodes": "ce", "num_envs": "ne",
    "eval_steps": "es", "eval_episodes": "ee",
    # fallback: first letter of each underscore-split word
}


def build_sweep_grid(config: dict) -> tuple[list[str], list[dict]]:
    """Scan config for list-valued keys and compute Cartesian product.

    Returns (swept_keys, list_of_scalar_configs).
    """
    hub_enabled = config.get("hub", True)
    swept_keys = []
    swept_values = []
    base = dict(config)

    for key, val in config.items():
        if not isinstance(val, list):
            continue
        if key in NON_SWEEPABLE_KEYS:
            continue
        if not hub_enabled and key in HUB_ONLY_KEYS:
            print(f"  [sweep] Skipping hub-only key '{key}' (hub=False), "
                  f"using first value: {val[0]}")
            base[key] = val[0]
            continue
        swept_keys.append(key)
        swept_values.append(val)

    if not swept_keys:
        # No list-valued keys: single config
        scalar = {k: (v[0] if isinstance(v, list) else v)
                  for k, v in base.items()}
        return [], [scalar]

    # Sort alphabetically for deterministic grid ordering
    # regardless of dict insertion order
    order = sorted(range(len(swept_keys)), key=lambda i: swept_keys[i])
    swept_keys = [swept_keys[i] for i in order]
    swept_values = [swept_values[i] for i in order]

    configs = []
    for combo in product(*swept_values):
        c = dict(base)
        for k, v in zip(swept_keys, combo):
            c[k] = v
        # Collapse any remaining list-valued keys that weren't swept
        for k, v in c.items():
            if isinstance(v, list):
                c[k] = v[0]
        configs.append(c)

    return swept_keys, configs


def make_run_label(idx: int, swept_keys: list[str], config: dict) -> str:
    """Generate a directory name like run_001_mc350_nl5."""
    parts = [f"run_{idx + 1:03d}"]
    for key in swept_keys:
        abbrev = KEY_ABBREV.get(
            key,
            "".join(w[0] for w in key.split("_")),
        )
        val = config[key]
        if isinstance(val, float) and val == int(val):
            val = int(val)
        parts.append(f"{abbrev}{val}")
    return "_".join(parts)


def make_param_key(swept_keys: list[str], config: dict) -> str:
    """Parameter-only key for manifest matching (no run index).

    Unlike ``make_run_label``, this is stable across grid changes —
    adding new parameter values doesn't shift indices and invalidate
    previously completed runs.
    """
    if not swept_keys:
        return "default"
    parts = []
    for key in swept_keys:
        abbrev = KEY_ABBREV.get(
            key,
            "".join(w[0] for w in key.split("_")),
        )
        val = config[key]
        if isinstance(val, float) and val == int(val):
            val = int(val)
        parts.append(f"{abbrev}{val}")
    return "_".join(parts)


def _migrate_manifest_keys(manifest: dict) -> None:
    """Migrate old manifests from ``run_NNN_params`` keys to param-only keys.

    Old format: ``{"completed": {"run_001_nl5_ir500": {...}}}``
    New format: ``{"completed": {"nl5_ir500": {...}}}``
    """
    completed = manifest.get("completed", {})
    migrated = {}
    changed = False
    for key, val in completed.items():
        new_key = re.sub(r'^run_\d+_', '', key)
        migrated[new_key] = val
        if new_key != key:
            changed = True
    if changed:
        manifest["completed"] = migrated


_DEFAULT_METRIC_COLS = [
    "control_eval_reward", "control_training_time_s",
    "treatment_training_time_s", "converged", "converge_reason",
    "total_time_s", "error",
]


def write_sweep_summary(
    sweep_dir: Path,
    swept_keys: list[str],
    results: list[dict],
    metric_cols: list[str] | None = None,
) -> None:
    """Write summary.csv with swept param columns + metric columns."""
    if not results:
        return

    if metric_cols is None:
        metric_cols = _DEFAULT_METRIC_COLS
    fieldnames = ["run_label"] + swept_keys + metric_cols
    csv_path = sweep_dir / "summary.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {"run_label": r["run_label"]}
            for k in swept_keys:
                row[k] = r.get(k)
            for k in metric_cols:
                row[k] = r.get(k)
            writer.writerow(row)


def print_sweep_table(
    swept_keys: list[str],
    results: list[dict],
) -> None:
    """Print a compact summary table to the terminal."""
    if not results:
        return

    metric_cols = ["control_eval_reward", "total_time_s", "converged", "error"]
    headers = ["#"] + swept_keys + metric_cols
    rows = []
    for i, r in enumerate(results):
        row = [str(i + 1)]
        for k in swept_keys:
            row.append(str(r.get(k, "")))
        for k in metric_cols:
            val = r.get(k)
            if val is None:
                row.append("-")
            elif isinstance(val, float):
                row.append(f"{val:.4f}" if abs(val) < 100 else f"{val:.1f}")
            else:
                row.append(str(val))
        rows.append(row)

    # Compute column widths
    widths = [max(len(h), *(len(r[i]) for r in rows))
              for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)

    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def run_sweep(config: dict) -> list[dict]:
    """Orchestrate a parameter sweep over a config dict.

    List-valued keys are expanded into a Cartesian product grid.
    Each combination is passed to ``run_single()``. Results are saved
    incrementally (crash-safe via manifest.json).

    **Pause/resume:** Ctrl+C during a sweep prints instructions for
    resuming. Set ``sweep_resume`` in the config to the sweep directory
    path, optionally edit swept values, and re-run. Completed runs are
    matched by parameter values (not index), so adding/removing grid
    points works seamlessly.

    Returns list of result dicts.
    """
    # --- Determine sweep directory (new or resumed) ---
    resume_dir = config.get("sweep_resume")

    if resume_dir:
        sweep_dir = Path(resume_dir)
        if not sweep_dir.is_absolute():
            sweep_dir = _PROJECT_ROOT / sweep_dir
        if not sweep_dir.exists():
            raise FileNotFoundError(f"Resume dir not found: {sweep_dir}")
        timestamp = sweep_dir.name.replace("sweep_", "")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sweep_dir = _PROJECT_ROOT / "results" / f"sweep_{timestamp}"

    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Save current config (overwrites on resume — original is in git/manifest)
    with open(sweep_dir / "sweep_config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    swept_keys, configs = build_sweep_grid(config)

    print("=" * 60)
    print(f"PARAMETER SWEEP: {len(configs)} configurations")
    print("=" * 60)
    if swept_keys:
        for key in swept_keys:
            vals = config[key]
            print(f"  {key}: {vals}")
    else:
        print("  (no list-valued keys found — running single config)")
    print(f"  Sweep dir: {sweep_dir}")
    print()

    # Sweep-local DB to avoid polluting the global DB
    db_path = sweep_dir / "sweep.duckdb"

    # Load or init manifest for crash recovery
    manifest_path = sweep_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        _migrate_manifest_keys(manifest)
        n_done = len(manifest.get("completed", {}))
        print(f"  Resuming: {n_done} runs already completed")
    else:
        manifest = {
            "timestamp": timestamp,
            "swept_keys": swept_keys,
            "num_configs": len(configs),
            "completed": {},
        }

    sweep_t0 = time.perf_counter()
    all_results = []

    try:
        for idx, cfg in enumerate(configs):
            label = make_run_label(idx, swept_keys, cfg)
            param_key = make_param_key(swept_keys, cfg)
            param_str = (
                ", ".join(f"{k}={cfg[k]}" for k in swept_keys)
                if swept_keys else "default"
            )

            # Skip if already completed (crash recovery / resume)
            if param_key in manifest["completed"]:
                print(f"\n[{idx + 1}/{len(configs)}] {label} — SKIPPED (already done)")
                result = dict(manifest["completed"][param_key])
                result["run_label"] = label
                for k in swept_keys:
                    result[k] = cfg[k]
                all_results.append(result)
                continue

            print()
            print("#" * 60)
            print(f"[{idx + 1}/{len(configs)}] {label} ({param_str})")
            print("#" * 60)

            run_dir = sweep_dir / label
            run_timestamp = f"{timestamp}_{idx + 1:03d}"

            try:
                summary = run_single(cfg, run_dir, run_timestamp, db_path=db_path)
            except Exception:
                tb = traceback.format_exc()
                print(f"\n  ERROR in {label}:\n{tb}")
                summary = {
                    "control_eval_reward": None,
                    "control_training_time_s": None,
                    "treatment_training_time_s": None,
                    "converged": None,
                    "converge_reason": None,
                    "total_time_s": round(time.perf_counter() - sweep_t0, 1),
                    "error": tb.splitlines()[-1],
                }

            result = dict(summary)
            result["run_label"] = label
            for k in swept_keys:
                result[k] = cfg[k]
            all_results.append(result)

            # Update manifest after each run (crash-safe)
            # Only mark successful runs as completed so failed ones retry on re-run
            if not summary.get("error"):
                manifest["completed"][param_key] = summary
                with open(manifest_path, "w") as f:
                    json.dump(manifest, f, indent=2, default=str)

    except KeyboardInterrupt:
        n_done = len(manifest["completed"])
        n_total = len(configs)
        try:
            rel_dir = sweep_dir.relative_to(_PROJECT_ROOT)
        except ValueError:
            rel_dir = sweep_dir
        print(f"\n\n{'=' * 60}")
        print("SWEEP PAUSED")
        print(f"{'=' * 60}")
        print(f"  Completed: {n_done}/{n_total} runs")
        print(f"  To resume (optionally with modified CONFIG), add:")
        print(f'    "sweep_resume": "{rel_dir}",')
        print(f"{'=' * 60}")
        return all_results

    # --- Summary (only reached if sweep completed without interruption) ---

    total_time = time.perf_counter() - sweep_t0
    write_sweep_summary(sweep_dir, swept_keys, all_results)

    # Generate faceted sweep plots
    if swept_keys and all_results:
        from src.analysis.plots import plot_sweep_results

        plots_dir = sweep_dir / "plots"
        saved_plots = plot_sweep_results(
            db_path=db_path,
            plots_dir=plots_dir,
            swept_keys=swept_keys,
            run_configs=all_results,
        )
        if saved_plots:
            print(f"\n  Sweep plots ({len(saved_plots)} files) saved to {plots_dir}/")

    print()
    print("=" * 60)
    print("SWEEP COMPLETE")
    print("=" * 60)
    print(f"  Total time: {total_time / 60:.1f} min")
    print(f"  Configs:    {len(configs)}")
    print(f"  Results:    {sweep_dir}")
    print(f"  Summary:    {sweep_dir / 'summary.csv'}")
    print(f"  DB:         {db_path}")
    print()

    if all_results:
        print_sweep_table(swept_keys, all_results)

    return all_results
