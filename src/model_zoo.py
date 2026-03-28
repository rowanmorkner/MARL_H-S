"""
Pretrained model zoo for warm-starting training runs.

Stores trained IPPO models at standard N values so new training runs can
transfer weights instead of training from scratch.

Directory layout:
    models/zoo/
      ippo/N5.zip, N10.zip, N15.zip, N20.zip
      registry.json

IPPO models have identical architecture (Box(5,), Discrete(5)) regardless
of N, so any IPPO checkpoint can warm-start any other.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from stable_baselines3 import PPO

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ZOO_DIR = _PROJECT_ROOT / "models" / "zoo"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _load_registry(zoo_dir: Path) -> dict:
    """Load the zoo registry, creating an empty one if missing."""
    registry_path = zoo_dir / "registry.json"
    if registry_path.exists():
        with open(registry_path) as f:
            return json.load(f)
    return {"models": []}


def _save_registry(zoo_dir: Path, registry: dict) -> None:
    """Write the registry to disk."""
    zoo_dir.mkdir(parents=True, exist_ok=True)
    with open(zoo_dir / "registry.json", "w") as f:
        json.dump(registry, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Save to zoo
# ---------------------------------------------------------------------------

def save_to_zoo(
    model: PPO,
    model_type: str,
    *,
    num_landlords: int,
    num_adopted: Optional[int] = None,
    architecture: str = "mlp",
    eval_reward: float = 0.0,
    training_steps: int = 0,
    extra_metadata: Optional[dict] = None,
    zoo_dir: Optional[Path] = None,
) -> Path:
    """
    Save a trained model to the zoo with metadata.

    Args:
        model: Trained SB3 PPO model.
        model_type: "ippo".
        num_landlords: Total number of landlords (N).
        num_adopted: Unused, kept for backward compatibility.
        architecture: "mlp" or "attention".
        eval_reward: Evaluation reward for quality ranking.
        training_steps: Total training timesteps.
        extra_metadata: Additional metadata to store.
        zoo_dir: Zoo directory. Defaults to models/zoo/.

    Returns:
        Path to the saved model file.
    """
    zoo_dir = zoo_dir or _DEFAULT_ZOO_DIR
    registry = _load_registry(zoo_dir)

    # Determine save path
    if model_type == "ippo":
        subdir = zoo_dir / "ippo"
        filename = f"N{num_landlords}.zip"
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    subdir.mkdir(parents=True, exist_ok=True)
    save_path = subdir / filename
    model.save(str(save_path.with_suffix("")))  # SB3 adds .zip

    # Build registry entry
    entry = {
        "type": model_type,
        "path": str(save_path.relative_to(zoo_dir)),
        "num_landlords": num_landlords,
        "architecture": architecture,
        "eval_reward": eval_reward,
        "training_steps": training_steps,
        "created": datetime.now().isoformat(),
    }
    if extra_metadata:
        entry.update(extra_metadata)

    # Replace existing entry for same type+params, or append
    registry["models"] = [
        m for m in registry["models"]
        if not _same_slot(m, entry)
    ]
    registry["models"].append(entry)
    _save_registry(zoo_dir, registry)

    return save_path


def _same_slot(a: dict, b: dict) -> bool:
    """Check if two registry entries occupy the same slot (same type + key params)."""
    if a["type"] != b["type"]:
        return False
    if a["type"] == "ippo":
        return a["num_landlords"] == b["num_landlords"]
    return False


# ---------------------------------------------------------------------------
# Load from zoo
# ---------------------------------------------------------------------------

def find_closest_ippo(
    target_n: int,
    zoo_dir: Optional[Path] = None,
) -> Optional[dict]:
    """
    Find the closest IPPO model in the zoo by number of landlords.

    IPPO architecture is N-independent (Box(5,), Discrete(5)), so any
    checkpoint works. We pick the closest N for best weight quality.

    Returns registry entry dict or None if zoo is empty.
    """
    zoo_dir = zoo_dir or _DEFAULT_ZOO_DIR
    registry = _load_registry(zoo_dir)

    candidates = [m for m in registry["models"] if m["type"] == "ippo"]
    if not candidates:
        return None

    # Sort by distance to target_n, then by eval_reward (higher = better)
    candidates.sort(key=lambda m: (abs(m["num_landlords"] - target_n), -m.get("eval_reward", 0)))
    return candidates[0]


def load_ippo_from_zoo(
    target_n: int,
    zoo_dir: Optional[Path] = None,
) -> Optional[PPO]:
    """
    Load the closest pretrained IPPO model from the zoo.

    Since IPPO architecture is identical for all N, this is a direct load.
    Returns None if no IPPO models exist in the zoo.
    """
    zoo_dir = zoo_dir or _DEFAULT_ZOO_DIR
    entry = find_closest_ippo(target_n, zoo_dir)
    if entry is None:
        return None

    model_path = zoo_dir / entry["path"]
    if not model_path.exists():
        return None

    print(f"  [zoo] Loading IPPO from N={entry['num_landlords']} "
          f"(target N={target_n}, reward={entry.get('eval_reward', '?')})")
    return PPO.load(str(model_path), device="cpu")


# ---------------------------------------------------------------------------
# Zoo summary
# ---------------------------------------------------------------------------

def list_zoo(zoo_dir: Optional[Path] = None) -> list[dict]:
    """List all models in the zoo."""
    zoo_dir = zoo_dir or _DEFAULT_ZOO_DIR
    registry = _load_registry(zoo_dir)
    return registry["models"]


def print_zoo(zoo_dir: Optional[Path] = None) -> None:
    """Print a formatted summary of the zoo contents."""
    models = list_zoo(zoo_dir)
    if not models:
        print("  Zoo is empty. Train models to populate it.")
        return

    print(f"\n  Model Zoo ({len(models)} models):")
    print(f"  {'Type':<15} {'Params':<15} {'Arch':<10} {'Reward':<10} {'Steps':<12}")
    print(f"  {'-'*62}")
    for m in sorted(models, key=lambda x: (x["type"], x["num_landlords"])):
        mtype = m["type"]
        params = f"N={m['num_landlords']}"
        arch = m.get("architecture", "mlp")
        reward = f"{m.get('eval_reward', 0):.4f}"
        steps = f"{m.get('training_steps', 0):,}"
        print(f"  {mtype:<15} {params:<15} {arch:<10} {reward:<10} {steps:<12}")
