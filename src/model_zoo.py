"""
Pretrained model zoo for warm-starting training runs.

Stores trained IPPO and hub models at standard N/K values so new training
runs can transfer weights instead of training from scratch. Cuts epoch
count from ~10 to ~2-3 in the alternating optimization loop.

Directory layout:
    models/zoo/
      ippo/N5.zip, N10.zip, N15.zip, N20.zip
      hub_partial/K3_N6.zip, K5_N10.zip, K10_N20.zip
      hub_direct/N5.zip, N10.zip, N20.zip
      registry.json

IPPO models have identical architecture (Box(5,), Discrete(5)) regardless
of N, so any IPPO checkpoint can warm-start any other.

Hub attention models have N-independent feature extractors (attention pools
over variable-length landlord sequences). Only the action head (Linear →
5*K) changes with K. Weight transfer copies all shared layers and maps
as many action groups as possible.
"""

from __future__ import annotations

import json
import io
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

import gymnasium
import numpy as np
import torch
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
        model_type: One of "ippo", "hub_partial", "hub_direct".
        num_landlords: Total number of landlords (N).
        num_adopted: Hub-controlled landlords (K). Required for hub_partial.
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
    elif model_type == "hub_partial":
        assert num_adopted is not None, "num_adopted required for hub_partial"
        subdir = zoo_dir / "hub_partial"
        filename = f"K{num_adopted}_N{num_landlords}.zip"
    elif model_type == "hub_direct":
        subdir = zoo_dir / "hub_direct"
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
    if num_adopted is not None:
        entry["num_adopted"] = num_adopted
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
    if a["type"] == "hub_partial":
        return (a.get("num_adopted") == b.get("num_adopted") and
                a["num_landlords"] == b["num_landlords"])
    if a["type"] == "hub_direct":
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


def find_closest_hub(
    target_k: int,
    target_n: int,
    model_type: str = "hub_partial",
    zoo_dir: Optional[Path] = None,
) -> Optional[dict]:
    """
    Find the closest hub model in the zoo.

    For hub_partial: matches by K (num_adopted), secondary by N.
    For hub_direct: matches by N.

    Returns registry entry dict or None if zoo is empty.
    """
    zoo_dir = zoo_dir or _DEFAULT_ZOO_DIR
    registry = _load_registry(zoo_dir)

    candidates = [m for m in registry["models"] if m["type"] == model_type]
    if not candidates:
        return None

    if model_type == "hub_partial":
        candidates.sort(key=lambda m: (
            abs(m.get("num_adopted", 0) - target_k),
            abs(m["num_landlords"] - target_n),
            -m.get("eval_reward", 0),
        ))
    else:
        candidates.sort(key=lambda m: (
            abs(m["num_landlords"] - target_n),
            -m.get("eval_reward", 0),
        ))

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


def load_hub_from_zoo(
    target_k: int,
    target_n: int,
    sim_config: Any,
    model_type: str = "hub_partial",
    hub_policy_kwargs: Optional[dict] = None,
    zoo_dir: Optional[Path] = None,
) -> Optional[PPO]:
    """
    Load the closest pretrained hub model, transferring weights if K differs.

    For attention-based hubs: all layers transfer except action_net, which
    is re-mapped for the new K.

    For MLP hubs: only works if N matches exactly (input dim = 4*N + 3).

    Returns None if no compatible hub models exist in the zoo.
    """
    zoo_dir = zoo_dir or _DEFAULT_ZOO_DIR
    entry = find_closest_hub(target_k, target_n, model_type, zoo_dir)
    if entry is None:
        return None

    model_path = zoo_dir / entry["path"]
    if not model_path.exists():
        return None

    source_k = entry.get("num_adopted", entry["num_landlords"])
    source_n = entry["num_landlords"]
    is_attention = entry.get("architecture") == "attention"

    # MLP hubs can only transfer if N matches (input dim depends on N)
    if not is_attention and source_n != target_n:
        print(f"  [zoo] Skipping MLP hub (N={source_n} != target N={target_n})")
        return None

    print(f"  [zoo] Loading hub from K={source_k}/N={source_n} "
          f"(target K={target_k}/N={target_n}, "
          f"arch={entry.get('architecture', 'mlp')}, "
          f"reward={entry.get('eval_reward', '?')})")

    source_model = PPO.load(str(model_path), device="cpu")

    # If K matches, no weight transfer needed
    if source_k == target_k and source_n == target_n:
        return source_model

    # Need to create a new model with target K/N and transfer weights
    return transfer_hub_weights(
        source_model=source_model,
        source_k=source_k,
        source_n=source_n,
        target_k=target_k,
        target_n=target_n,
        sim_config=sim_config,
        hub_policy_kwargs=hub_policy_kwargs,
        is_attention=is_attention,
    )


# ---------------------------------------------------------------------------
# Weight transfer
# ---------------------------------------------------------------------------

def transfer_hub_weights(
    source_model: PPO,
    source_k: int,
    source_n: int,
    target_k: int,
    target_n: int,
    sim_config: Any,
    hub_policy_kwargs: Optional[dict] = None,
    is_attention: bool = True,
) -> PPO:
    """
    Transfer hub model weights from source K/N to target K/N.

    For attention models:
      - Feature extractor (landlord_proj, attention, globals_proj): transfer directly
        (N-independent thanks to mean-pooling)
      - MLP extractor (policy_net, value_net): transfer directly
        (input dim = embed_dim + 3, fixed)
      - Action head: map landlord action groups (5 logits each)
        Copy min(source_K, target_K) groups, zero-init the rest
      - Value head: transfer directly (always 1 output)

    For MLP models (source_n == target_n only):
      - All layers transfer directly except action head

    Args:
        source_model: Pretrained PPO model.
        source_k, source_n: Source model's K and N.
        target_k, target_n: Target K and N.
        sim_config: SimulationConfig for creating the target env.
        hub_policy_kwargs: Policy kwargs for the target model.
        is_attention: Whether the model uses attention features.

    Returns:
        New PPO model with transferred weights.
    """
    import gymnasium

    # Create target env to get correct obs/action spaces
    if hub_policy_kwargs and "features_extractor_kwargs" in hub_policy_kwargs:
        # Update num_landlords in the attention extractor
        hub_policy_kwargs = dict(hub_policy_kwargs)
        hub_policy_kwargs["features_extractor_kwargs"] = dict(
            hub_policy_kwargs["features_extractor_kwargs"],
            num_landlords=target_n,
        )

    # Build a dummy env with target spaces
    obs_space = gymnasium.spaces.Box(
        low=0.0, high=1.0, shape=(4 * target_n + 3,), dtype=np.float32,
    )
    act_space = gymnasium.spaces.MultiDiscrete([5] * target_k)
    dummy_env = gymnasium.make(
        "CartPole-v1",  # placeholder, we override spaces
    )
    # Override spaces on a simple wrapper
    dummy_env = _SpaceOverrideEnv(obs_space, act_space, sim_config.num_steps)

    _policy_kwargs = hub_policy_kwargs or dict(net_arch=[64, 64])
    target_model = PPO(
        "MlpPolicy",
        dummy_env,
        learning_rate=3e-4,
        n_steps=sim_config.num_steps,
        batch_size=64,
        device="cpu",
        policy_kwargs=_policy_kwargs,
    )
    dummy_env.close()

    # Transfer weights
    source_params = dict(source_model.policy.named_parameters())
    target_params = dict(target_model.policy.named_parameters())

    transferred = 0
    reinitialized = 0

    with torch.no_grad():
        for name, target_param in target_params.items():
            if name not in source_params:
                continue

            source_param = source_params[name]

            if source_param.shape == target_param.shape:
                # Same shape: direct copy
                target_param.copy_(source_param)
                transferred += 1

            elif "action_net" in name:
                # Action head: Linear(hidden → 5*K)
                # Transfer as many landlord action groups as possible
                transfer_k = min(source_k, target_k)
                transfer_size = transfer_k * 5

                if source_param.dim() == 2:
                    # Weight matrix: (5*K, hidden)
                    target_param[:transfer_size, :] = source_param[:transfer_size, :]
                    if target_k > source_k:
                        # Zero-init new landlord action groups
                        target_param[transfer_size:, :] = 0.0
                elif source_param.dim() == 1:
                    # Bias: (5*K,)
                    target_param[:transfer_size] = source_param[:transfer_size]
                    if target_k > source_k:
                        target_param[transfer_size:] = 0.0

                transferred += 1
                if target_k != source_k:
                    reinitialized += 1

            else:
                # Different shape, not action_net — skip (use random init)
                reinitialized += 1
                print(f"  [zoo] Shape mismatch for {name}: "
                      f"{source_param.shape} -> {target_param.shape}, using random init")

    print(f"  [zoo] Transferred {transferred} params, {reinitialized} re-initialized")
    return target_model


class _SpaceOverrideEnv(gymnasium.Env):
    """Minimal Gymnasium env with overridden spaces for model construction."""

    def __init__(self, obs_space, act_space, max_steps=120):
        super().__init__()
        self.observation_space = obs_space
        self.action_space = act_space
        self._max_steps = max_steps
        self._step = 0

    def reset(self, seed=None, options=None):
        self._step = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        self._step += 1
        obs = self.observation_space.sample()
        return obs, 0.0, False, self._step >= self._max_steps, {}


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
        print("  Zoo is empty. Run scripts/build_zoo.py to populate it.")
        return

    print(f"\n  Model Zoo ({len(models)} models):")
    print(f"  {'Type':<15} {'Params':<15} {'Arch':<10} {'Reward':<10} {'Steps':<12}")
    print(f"  {'-'*62}")
    for m in sorted(models, key=lambda x: (x["type"], x.get("num_adopted", 0), x["num_landlords"])):
        mtype = m["type"]
        if mtype == "hub_partial":
            params = f"K={m.get('num_adopted')}/N={m['num_landlords']}"
        else:
            params = f"N={m['num_landlords']}"
        arch = m.get("architecture", "mlp")
        reward = f"{m.get('eval_reward', 0):.4f}"
        steps = f"{m.get('training_steps', 0):,}"
        print(f"  {mtype:<15} {params:<15} {arch:<10} {reward:<10} {steps:<12}")
