#!/usr/bin/env python3
"""
Two-level alternating optimization training script.

Implements the Zheng et al. (2022) style alternating training loop that
co-trains a Hub policy and landlord IPPO policies:

  For each outer epoch:
    1. Freeze Hub -> train landlords (IPPO) against frozen Hub
    2. Freeze landlords -> train Hub (PPO) against frozen landlords
    3. Log metrics, save checkpoints, check convergence

Usage:
  uv run python scripts/train_two_level.py
  uv run python scripts/train_two_level.py --outer-epochs 15 --landlord-steps 100000 --hub-steps 100000
  uv run python scripts/train_two_level.py --save-dir models/two_level_1 --tensorboard runs/two_level
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.config import SimulationConfig, add_simulation_args, sim_config_from_args
from src.environment.hub_spoke_env import HubSpokeHousingMarketEnv
from src.training import (
    TrainingConfig,
    create_frozen_hub_policy,
    create_frozen_landlord_policies,
    make_env,
    thaw_policy,
    train_hub,
    train_ippo,
    warm_start_landlord_model,
)

_PROJECT_ROOT = Path(__file__).parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"


def _next_save_dir() -> Path:
    """Find the next sequential save directory (models/two_level_1, two_level_2, ...)."""
    import re
    max_index = 0
    if _MODELS_DIR.exists():
        for entry in _MODELS_DIR.iterdir():
            match = re.fullmatch(r"two_level_(\d+)", entry.name)
            if match:
                max_index = max(max_index, int(match.group(1)))
    return _MODELS_DIR / f"two_level_{max_index + 1}"


# ---------------------------------------------------------------------------
# Convergence checker
# ---------------------------------------------------------------------------

class ConvergenceChecker:
    """
    Checks multiple convergence criteria across outer epochs.

    Convergence is declared when any of the following hold:
      - Landlord reward variance < threshold over last K epochs
      - Hub compliance rate slope < threshold over last K epochs
      - Price coefficient of variation < threshold
      - Max outer epochs reached
    """

    def __init__(
        self,
        reward_var_threshold: float = 0.01,
        compliance_slope_threshold: float = 0.005,
        price_cv_threshold: float = 0.02,
        window_size: int = 5,
    ):
        self._reward_var_threshold = reward_var_threshold
        self._compliance_slope_threshold = compliance_slope_threshold
        self._price_cv_threshold = price_cv_threshold
        self._window_size = window_size

        # Rolling history buffers
        self._landlord_rewards: list[float] = []
        self._compliance_rates: list[float] = []
        self._price_cvs: list[float] = []

    def update(self, landlord_reward: float, compliance_rate: float, price_cv: float) -> None:
        """Record metrics from the latest outer epoch."""
        self._landlord_rewards.append(landlord_reward)
        self._compliance_rates.append(compliance_rate)
        self._price_cvs.append(price_cv)

    def is_converged(self) -> tuple[bool, str]:
        """
        Check if training has converged.

        Returns:
            (converged, reason) — True + reason string if converged, else (False, "").
        """
        K = self._window_size

        # Need at least K epochs of data
        if len(self._landlord_rewards) < K:
            return False, ""

        window_rewards = self._landlord_rewards[-K:]
        window_compliance = self._compliance_rates[-K:]
        window_price_cv = self._price_cvs[-K:]

        # Check 1: Landlord reward variance stabilized
        reward_var = float(np.var(window_rewards))
        if reward_var < self._reward_var_threshold:
            return True, f"landlord reward variance {reward_var:.6f} < {self._reward_var_threshold}"

        # Check 2: Compliance rate slope is flat (linear regression slope)
        if len(window_compliance) >= 2:
            x = np.arange(K, dtype=np.float64)
            y = np.array(window_compliance, dtype=np.float64)
            # Simple linear regression slope: cov(x,y) / var(x)
            slope = float(np.cov(x, y)[0, 1] / max(np.var(x), 1e-10))
            if abs(slope) < self._compliance_slope_threshold:
                return True, f"compliance slope {abs(slope):.6f} < {self._compliance_slope_threshold}"

        # Check 3: Price coefficient of variation is low
        latest_cv = window_price_cv[-1]
        if latest_cv < self._price_cv_threshold:
            return True, f"price CV {latest_cv:.6f} < {self._price_cv_threshold}"

        return False, ""


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_two_level(
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    save_dir: Path,
    outer_epochs: int = 15,
    landlord_steps: int = 100_000,
    hub_steps: int = 100_000,
    hub_lr: float = 3e-4,
    batch_size: int = 2048,
    num_envs: int = 4,
    warm_start_path: Path | None = None,
    tensorboard_dir: Path | None = None,
    convergence_window: int = 5,
    reward_var_threshold: float = 0.01,
    compliance_slope_threshold: float = 0.005,
    price_cv_threshold: float = 0.02,
    hub_policy_kwargs: dict | None = None,
) -> dict:
    """
    Run the two-level alternating optimization training loop.

    Returns dict with keys: hub_model, landlord_model, training_log,
    converged, converge_reason, total_time_s.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    N = sim_config.num_landlords
    landlord_episodes = train_config.episodes

    # Convergence checker
    convergence = ConvergenceChecker(
        reward_var_threshold=reward_var_threshold,
        compliance_slope_threshold=compliance_slope_threshold,
        price_cv_threshold=price_cv_threshold,
        window_size=convergence_window,
    )

    # Training log (epoch-by-epoch metrics)
    training_log: list[dict] = []

    # Print configuration summary
    print("=" * 60)
    print("TWO-LEVEL ALTERNATING OPTIMIZATION")
    print("=" * 60)
    print(f"\nMarket: {N} landlords, {sim_config.num_tenants} tenants, "
          f"{sim_config.num_steps} months/episode")
    print(f"Hub reward variant: {sim_config.hub_reward_variant}")
    print(f"\nTraining:")
    print(f"  Outer epochs: {outer_epochs}")
    print(f"  Landlord steps/epoch: {landlord_steps:,} "
          f"(~{landlord_episodes} episodes)")
    print(f"  Hub steps/epoch: {hub_steps:,}")
    print(f"  Landlord LR: {train_config.learning_rate}  |  Hub LR: {hub_lr}")
    print(f"  Batch size: {batch_size}")
    print(f"  Parallel envs: {num_envs}")
    print(f"  Save dir: {save_dir}")
    if tensorboard_dir:
        print(f"  TensorBoard: {tensorboard_dir}")
    print(f"\nConvergence: window={convergence_window}, "
          f"reward_var<{reward_var_threshold}, "
          f"compliance_slope<{compliance_slope_threshold}, "
          f"price_cv<{price_cv_threshold}")
    print()

    # Save full config (simulation + training hyperparams)
    config_dict = {
        "simulation": asdict(sim_config),
        "training": {
            "outer_epochs": outer_epochs,
            "landlord_steps": landlord_steps,
            "hub_steps": hub_steps,
            "landlord_lr": train_config.learning_rate,
            "hub_lr": hub_lr,
            "batch_size": batch_size,
            "num_envs": num_envs,
            "hub_net_arch": [64, 64],
            "hub_ent_coef": 0.01,
            "hub_gamma": 0.99,
            "landlord_net_arch": list(train_config.net_arch),
            "landlord_gamma": train_config.gamma,
        },
        "convergence": {
            "window": convergence_window,
            "reward_var_threshold": reward_var_threshold,
            "compliance_slope_threshold": compliance_slope_threshold,
            "price_cv_threshold": price_cv_threshold,
        },
    }
    with open(save_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2, default=str)

    # -----------------------------------------------------------------------
    # 1. Initialize policies (optionally warm-started from control model)
    # -----------------------------------------------------------------------
    hub_model = None       # Will be created on first train_hub() call
    landlord_model = None  # Will be created on first train_ippo() call

    if warm_start_path is not None:
        # Create a temporary treatment env to get the right obs space
        temp_env = make_env(sim_config, num_vec_envs=1, num_cpus=0,
                            env_class=HubSpokeHousingMarketEnv)
        landlord_model = warm_start_landlord_model(
            control_model_path=warm_start_path,
            treatment_env=temp_env,
            train_config=train_config,
            sim_config=sim_config,
        )
        temp_env.close()
        print(f"  Warm-started landlord model from {warm_start_path}")

    total_start = time.perf_counter()

    # -----------------------------------------------------------------------
    # 2. Alternating optimization loop
    # -----------------------------------------------------------------------
    converged = False
    converge_reason = ""

    from src.dashboard import DashboardCallback

    for epoch in range(outer_epochs):
        epoch_start = time.perf_counter()
        last_epoch_metrics = training_log[-1] if training_log else {}

        # -------------------------------------------------------------------
        # 2a. FREEZE Hub -> train landlord IPPO
        # -------------------------------------------------------------------

        # Build frozen hub policy (None on first epoch -> Hub env uses default "Hold")
        hub_policy_fn = None
        if hub_model is not None:
            hub_policy_fn = create_frozen_hub_policy(hub_model, N)

        # Thaw landlord model so it can be trained again
        if landlord_model is not None:
            thaw_policy(landlord_model)

        # save_dir=None: skip internal saves — we save checkpoints explicitly below
        phase_a_cb = DashboardCallback(
            total_timesteps=landlord_steps,
            phase_name="Phase A: Landlord IPPO",
            epoch_num=epoch + 1,
            total_epochs=outer_epochs,
            epoch_metrics=last_epoch_metrics,
        )

        landlord_results = train_ippo(
            sim_config=sim_config,
            train_config=train_config,
            save_dir=None,
            verbose=0,
            tensorboard_dir=tensorboard_dir,
            num_vec_envs=num_envs,
            env_class=HubSpokeHousingMarketEnv,
            env_kwargs={"hub_policy": hub_policy_fn},
            landlord_model=landlord_model,
            dashboard=False,
            extra_callbacks=[phase_a_cb],
        )
        landlord_model = landlord_results["landlord_model"]

        # Save landlord checkpoint
        landlord_model.save(str(save_dir / f"landlord_epoch_{epoch}"))

        # -------------------------------------------------------------------
        # 2b. FREEZE landlords -> train Hub PPO
        # -------------------------------------------------------------------

        frozen_landlord = create_frozen_landlord_policies(landlord_model)

        # Thaw hub model so it can be trained again
        if hub_model is not None:
            thaw_policy(hub_model)

        phase_b_cb = DashboardCallback(
            total_timesteps=hub_steps,
            phase_name="Phase B: Hub PPO",
            epoch_num=epoch + 1,
            total_epochs=outer_epochs,
            epoch_metrics=last_epoch_metrics,
        )

        # save_dir=None: skip internal saves — we save checkpoints explicitly below
        hub_results = train_hub(
            sim_config=sim_config,
            frozen_landlord_policies=frozen_landlord,
            total_timesteps=hub_steps,
            learning_rate=hub_lr,
            batch_size=batch_size,
            save_dir=None,
            hub_model=hub_model,
            verbose=0,
            tensorboard_dir=tensorboard_dir,
            num_vec_envs=num_envs,
            hub_policy_kwargs=hub_policy_kwargs,
            callback=phase_b_cb,
        )
        hub_model = hub_results["hub_model"]

        # Save hub checkpoint
        hub_model.save(str(save_dir / f"hub_epoch_{epoch}"))

        # -------------------------------------------------------------------
        # 2c. Compute epoch metrics
        # -------------------------------------------------------------------
        # Run one evaluation episode to collect compliance + price data
        epoch_metrics = _evaluate_epoch(sim_config, hub_model, landlord_model)

        epoch_time = time.perf_counter() - epoch_start
        epoch_record = {
            "outer_epoch": epoch,
            "landlord_mean_reward": landlord_results["total_eval_reward"],
            "landlord_reward_std": epoch_metrics["landlord_reward_std"],
            "landlord_training_time_s": landlord_results["training_time_s"],
            "hub_mean_reward": hub_results["mean_eval_reward"],
            "hub_training_time_s": hub_results["training_time_s"],
            "compliance_rate": epoch_metrics["compliance_rate"],
            "mean_price": epoch_metrics["mean_price"],
            "price_cv": epoch_metrics["price_cv"],
            "vacancy_rate": epoch_metrics["vacancy_rate"],
            "hhi": epoch_metrics["hhi"],
            "epoch_time_s": round(epoch_time, 2),
        }
        training_log.append(epoch_record)

        print(f"\n  Epoch {epoch + 1} metrics:")
        print(f"    compliance_rate = {epoch_metrics['compliance_rate']:.4f}")
        print(f"    mean_price      = ${epoch_metrics['mean_price']:.2f}")
        print(f"    price_cv        = {epoch_metrics['price_cv']:.4f}")
        print(f"    vacancy_rate    = {epoch_metrics['vacancy_rate']:.4f}")
        print(f"    landlord_rew_std= {epoch_metrics['landlord_reward_std']:.4f}")
        print(f"    hhi             = {epoch_metrics['hhi']:.4f}")
        print(f"    epoch_time      = {epoch_time:.1f}s")

        # Save training log after each epoch (incremental, crash-safe)
        with open(save_dir / "training_log.json", "w") as f:
            json.dump(training_log, f, indent=2)

        # -------------------------------------------------------------------
        # 2d. Check convergence
        # -------------------------------------------------------------------
        convergence.update(
            landlord_reward=landlord_results["total_eval_reward"],
            compliance_rate=epoch_metrics["compliance_rate"],
            price_cv=epoch_metrics["price_cv"],
        )
        converged, converge_reason = convergence.is_converged()
        if converged:
            print(f"\n  ** CONVERGED: {converge_reason} **")
            break

    # -----------------------------------------------------------------------
    # 3. Save final models
    # -----------------------------------------------------------------------
    if landlord_model is not None:
        landlord_model.save(str(save_dir / "landlord_model"))
    if hub_model is not None:
        hub_model.save(str(save_dir / "hub_model"))

    total_time = time.perf_counter() - total_start

    # -----------------------------------------------------------------------
    # 4. Print training summary
    # -----------------------------------------------------------------------
    print()
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    epochs_run = len(training_log)
    print(f"  Epochs completed: {epochs_run}/{outer_epochs}")
    if converged:
        print(f"  Converged: {converge_reason}")
    else:
        print(f"  Converged: No (max epochs reached)")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Save dir: {save_dir}")

    if training_log:
        final = training_log[-1]
        print(f"\n  Final metrics:")
        print(f"    Landlord reward: {final['landlord_mean_reward']:.4f}")
        print(f"    Landlord std:    {final['landlord_reward_std']:.4f}")
        print(f"    Hub reward:      {final['hub_mean_reward']:.4f}")
        print(f"    Compliance:      {final['compliance_rate']:.4f}")
        print(f"    Mean price:      ${final['mean_price']:.2f}")
        print(f"    Price CV:        {final['price_cv']:.4f}")
        print(f"    Vacancy:         {final['vacancy_rate']:.4f}")
        print(f"    HHI:             {final['hhi']:.4f}")

    print("\nTraining complete!")

    return {
        "hub_model": hub_model,
        "landlord_model": landlord_model,
        "training_log": training_log,
        "converged": converged,
        "converge_reason": converge_reason,
        "total_time_s": round(total_time, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Two-level alternating optimization: Hub + landlord IPPO"
    )

    # --- Training-specific flags ---
    parser.add_argument(
        "--outer-epochs", type=int, default=15,
        help="Number of outer alternating epochs (default: 15)",
    )
    parser.add_argument(
        "--landlord-steps", type=int, default=100_000,
        help="Timesteps per landlord IPPO training phase (default: 100000)",
    )
    parser.add_argument(
        "--hub-steps", type=int, default=100_000,
        help="Timesteps per Hub PPO training phase (default: 100000)",
    )
    parser.add_argument(
        "--lr", "--learning-rate", type=float, default=3e-4,
        help="Landlord IPPO learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--hub-lr", type=float, default=3e-4,
        help="Hub PPO learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2048,
        help="Mini-batch size for PPO updates (default: 2048)",
    )
    parser.add_argument(
        "--num-envs", type=int, default=4,
        help="Number of parallel env copies for landlord and hub rollouts (default: 4)",
    )
    parser.add_argument(
        "--save-dir", type=Path, default=None,
        help="Directory to save models + logs (default: models/two_level_N)",
    )
    parser.add_argument(
        "--tensorboard", type=Path, default=None, metavar="DIR",
        help="Enable TensorBoard logging to DIR",
    )

    # --- Warm-start from control model ---
    parser.add_argument(
        "--warm-start", type=Path, default=None, metavar="MODEL_PATH",
        help="Path to pre-trained control IPPO model (.zip) for warm-starting treatment landlords",
    )

    # --- Convergence tuning ---
    parser.add_argument(
        "--convergence-window", type=int, default=5,
        help="Number of outer epochs for convergence checks (default: 5)",
    )
    parser.add_argument(
        "--reward-var-threshold", type=float, default=0.01,
        help="Landlord reward variance threshold for convergence (default: 0.01)",
    )
    parser.add_argument(
        "--compliance-slope-threshold", type=float, default=0.005,
        help="Compliance rate slope threshold for convergence (default: 0.005)",
    )
    parser.add_argument(
        "--price-cv-threshold", type=float, default=0.02,
        help="Price coefficient of variation threshold for convergence (default: 0.02)",
    )

    # --- Shared simulation flags (from config.py) ---
    add_simulation_args(parser)
    # Override lease-term default: shorter leases = faster RL feedback
    parser.set_defaults(lease_term=3)

    args = parser.parse_args()

    # Resolve save directory
    if args.save_dir is None:
        args.save_dir = _next_save_dir()

    # Build simulation config from CLI args
    sim_config = sim_config_from_args(args)

    # Landlord training config: convert total timesteps to episodes
    landlord_episodes = max(
        1,
        args.landlord_steps // (sim_config.num_steps * sim_config.num_landlords),
    )
    train_config = TrainingConfig(
        episodes=landlord_episodes,
        learning_rate=args.lr,
        batch_size=args.batch_size,
    )

    result = train_two_level(
        sim_config=sim_config,
        train_config=train_config,
        save_dir=args.save_dir,
        outer_epochs=args.outer_epochs,
        landlord_steps=args.landlord_steps,
        hub_steps=args.hub_steps,
        hub_lr=args.hub_lr,
        batch_size=args.batch_size,
        num_envs=args.num_envs,
        warm_start_path=args.warm_start,
        tensorboard_dir=args.tensorboard,
        convergence_window=args.convergence_window,
        reward_var_threshold=args.reward_var_threshold,
        compliance_slope_threshold=args.compliance_slope_threshold,
        price_cv_threshold=args.price_cv_threshold,
    )


def _evaluate_epoch(
    config: SimulationConfig,
    hub_model,
    landlord_model,
) -> dict:
    """
    Run one evaluation episode with current hub + landlord policies
    to collect compliance, price, vacancy, reward, and HHI metrics.

    Returns dict with compliance_rate, mean_price, price_cv, vacancy_rate,
    landlord_reward_std, hhi.
    """
    from src.environment.hub_training_env import HubTrainingEnv

    N = config.num_landlords

    # Freeze models for deterministic evaluation, then thaw them back after.
    # deepcopy doesn't work on trained PyTorch models (non-leaf tensors),
    # so we freeze in-place and restore afterward.
    hub_policy_fn = create_frozen_hub_policy(hub_model, N)
    frozen_landlord = create_frozen_landlord_policies(landlord_model)

    # Use HubTrainingEnv for evaluation — it gives us compliance + reward data
    eval_env = HubTrainingEnv(
        config=config,
        frozen_landlord_policies=frozen_landlord,
    )

    obs, info = eval_env.reset()
    compliance_flags: list[float] = []
    # Per-step cross-landlord price CVs (dispersion across landlords at each step)
    step_price_cvs: list[float] = []
    # Per-step mean prices (for overall mean_price metric)
    step_mean_prices: list[float] = []
    # Per-landlord reward accumulators (keyed by agent name)
    landlord_episode_rewards: dict[str, float] = {}

    done = False
    while not done:
        action = hub_policy_fn(obs)
        obs, reward, terminated, truncated, info = eval_env.step(action)

        # Collect compliance data from step info
        if "compliance_rate" in info:
            compliance_flags.append(info["compliance_rate"])

        # Collect per-landlord rewards for reward_std calculation
        landlord_rewards = info.get("landlord_rewards", {})
        for agent, r in landlord_rewards.items():
            landlord_episode_rewards[agent] = landlord_episode_rewards.get(agent, 0.0) + r

        # Collect per-landlord prices for cross-landlord CV
        inner_env = eval_env._inner_env
        landlord_prices = inner_env._prices.copy()
        step_mean = float(np.mean(landlord_prices))
        step_mean_prices.append(step_mean)
        # Cross-landlord CV: std across landlords / mean at this step
        if step_mean > 0:
            step_price_cvs.append(float(np.std(landlord_prices) / step_mean))
        else:
            step_price_cvs.append(0.0)

        done = terminated or truncated

    # Compute summary metrics
    compliance_rate = float(np.mean(compliance_flags)) if compliance_flags else 0.0
    mean_price = float(np.mean(step_mean_prices)) if step_mean_prices else 0.0

    # Price CV: average cross-landlord dispersion across episode steps
    price_cv = float(np.mean(step_price_cvs)) if step_price_cvs else 0.0

    # Landlord reward std (across agents for this episode)
    if landlord_episode_rewards:
        reward_values = list(landlord_episode_rewards.values())
        landlord_reward_std = float(np.std(reward_values))
    else:
        landlord_reward_std = 0.0

    # Vacancy from last step
    last_result = inner_env._last_result
    if last_result is not None:
        vacancy_rate = float(last_result.vacancies / config.num_tenants)
        # HHI: Herfindahl-Hirschman Index based on occupancy market shares
        # Each landlord's share = their_occupied_units / total_occupied_units
        occupied = last_result.occupancy * config.units_per_landlord
        total_occupied = float(np.sum(occupied))
        if total_occupied > 0:
            shares = occupied / total_occupied
            hhi = float(np.sum(shares ** 2))
        else:
            hhi = 1.0 / N  # Equal share fallback
    else:
        vacancy_rate = 0.0
        hhi = 1.0 / N

    eval_env.close()

    # Thaw models so they can be trained again in the next outer epoch
    thaw_policy(hub_model)
    thaw_policy(landlord_model)

    return {
        "compliance_rate": round(compliance_rate, 4),
        "mean_price": round(mean_price, 2),
        "price_cv": round(price_cv, 4),
        "vacancy_rate": round(vacancy_rate, 4),
        "landlord_reward_std": round(landlord_reward_std, 4),
        "hhi": round(hhi, 4),
    }


if __name__ == "__main__":
    main()
