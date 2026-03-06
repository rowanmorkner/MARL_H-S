"""
Core IPPO training logic: environment wrappers, config, and train function.

Extracted from scripts/train_ippo.py so that training can be imported
by other callers (e.g. Modal sweep, notebooks) without going through argparse.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

from src.config import SimulationConfig
from src.environment import HousingMarketEnv


# ---------------------------------------------------------------------------
# Freeze / thaw utilities for alternating optimization
# ---------------------------------------------------------------------------

def freeze_policy(model: PPO) -> PPO:
    """
    Freeze an SB3 PPO model in-place for use as a fixed policy.

    Sets the policy to eval mode and disables gradient tracking on all
    parameters to save memory. The model can still be used for inference
    via model.predict(obs, deterministic=True).

    SB3's predict() already wraps inference in torch.no_grad(), so no
    additional context manager is needed at call sites.

    Call thaw_policy() to re-enable training on the same model.

    Args:
        model: A trained (or partially trained) SB3 PPO model.

    Returns:
        The same model (mutated in-place), for chaining convenience.
    """
    model.policy.set_training_mode(False)
    for param in model.policy.parameters():
        param.requires_grad_(False)
    return model


def thaw_policy(model: PPO) -> PPO:
    """
    Thaw a previously frozen SB3 PPO model so it can be trained again.

    Re-enables gradient tracking on all parameters and sets the policy
    back to training mode. This is the inverse of freeze_policy().

    Args:
        model: A frozen SB3 PPO model.

    Returns:
        The same model (mutated in-place), for chaining convenience.
    """
    model.policy.set_training_mode(True)
    for param in model.policy.parameters():
        param.requires_grad_(True)
    return model


def create_frozen_hub_policy(
    hub_model: PPO,
    num_landlords: int,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Create a frozen hub policy callable for HubSpokeHousingMarketEnv.

    Returns a function matching the hub_policy signature:
        (hub_obs: NDArray[float32]) -> NDArray[int64] of shape (num_landlords,)

    The hub model is frozen in-place (eval mode, no gradients).

    WARNING: The returned closure captures hub_model by reference. If the
    model is later thawed and retrained (as in the alternating loop), the
    closure's behavior will change. This is intentional for the two-level
    loop but callers should be aware.

    Args:
        hub_model: Trained PPO model with MultiDiscrete([5]*N) action space.
        num_landlords: Expected number of landlords (N). Used to validate
            the model's action space shape.

    Returns:
        Callable suitable for HubSpokeHousingMarketEnv(hub_policy=...).
    """
    # Validate action space shape matches num_landlords
    act_shape = hub_model.action_space.shape
    assert act_shape == (num_landlords,), (
        f"Hub model action space shape {act_shape} does not match "
        f"num_landlords={num_landlords}. Expected ({num_landlords},)."
    )

    freeze_policy(hub_model)

    def _hub_policy(hub_obs: np.ndarray) -> np.ndarray:
        """Deterministic hub inference: obs -> array of N recommendations."""
        action, _ = hub_model.predict(hub_obs, deterministic=True)
        return np.asarray(action, dtype=np.int64)

    return _hub_policy


def create_frozen_landlord_policies(
    landlord_model: PPO,
) -> PPO:
    """
    Freeze a landlord IPPO model for use inside HubTrainingEnv.

    HubTrainingEnv._get_landlord_actions() already accepts a raw PPO model
    and calls model.predict(obs, deterministic=True) per agent. We freeze
    the model in-place and return it directly — no wrapper needed.

    Args:
        landlord_model: Trained shared-parameter IPPO model.

    Returns:
        The frozen PPO model, compatible with
        HubTrainingEnv(frozen_landlord_policies=...).
    """
    return freeze_policy(landlord_model)


# ---------------------------------------------------------------------------
# VecEnv adapter (bridges SuperSuit → SB3)
# ---------------------------------------------------------------------------

class SB3VecEnvAdapter(VecEnv):
    """
    Adapter that wraps SuperSuit's MarkovVectorEnv for SB3 compatibility.

    SuperSuit's pettingzoo_env_to_vec_env_v1 returns (obs, info) tuples from
    reset(), but SB3 expects just obs. This wrapper strips the info dict.
    It also handles the step() return format differences.
    """

    def __init__(self, vec_env):
        self._vec_env = vec_env
        # Pre-declare _actions so Pylance doesn't flag it as possibly undefined
        self._actions: np.ndarray = np.array([])
        num_envs = vec_env.num_envs
        observation_space = vec_env.observation_space
        action_space = vec_env.action_space
        super().__init__(num_envs, observation_space, action_space)

    def reset(self) -> np.ndarray:
        """Reset and return only observations (strip infos)."""
        result = self._vec_env.reset()
        if isinstance(result, tuple):
            return result[0]
        return result

    def step_async(self, actions: np.ndarray) -> None:
        """Submit actions to the environment."""
        self._actions = actions

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Wait for step to complete and return (obs, rewards, dones, infos)."""
        result = self._vec_env.step(self._actions)
        # SuperSuit returns (obs, rewards, terminateds, truncateds, infos)
        # SB3 expects (obs, rewards, dones, infos)
        obs, rewards, terminateds, truncateds, infos = result
        # SB3 uses a single "dones" array (terminated | truncated)
        dones = np.logical_or(terminateds, truncateds)
        return obs, rewards, dones, infos

    def close(self) -> None:
        self._vec_env.close()

    def env_is_wrapped(self, wrapper_class: type, indices: VecEnvIndices = None) -> list[bool]:
        return [False] * self.num_envs

    # REVIEW(zen): "Errors should never pass silently." env_method, set_attr, and seed all
    # silently return dummy values or no-op. SB3 may call these expecting real behavior.
    # At minimum, log a warning so debugging isn't a mystery.
    def env_method(self, method_name: str, *method_args: Any, indices: VecEnvIndices = None, **method_kwargs: Any) -> list[Any]:
        """Proxy method calls to the underlying env (limited support)."""
        return [None] * self.num_envs

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        """Return attribute from underlying env for each sub-env."""
        # SB3 calls get_attr("render_mode") during __init__
        if attr_name == "render_mode":
            return [None] * self.num_envs
        return [getattr(self._vec_env, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        """Set attribute on underlying env (no-op for most attrs)."""
        pass

    def seed(self, seed: Optional[int] = None) -> Sequence[int | None]:
        """Seed is handled by the underlying PettingZoo env config."""
        return [seed] * self.num_envs


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def make_env(
    config: SimulationConfig,
    num_vec_envs: int = 1,
    num_cpus: int = 0,
    env_class: Optional[type] = None,
    env_kwargs: Optional[dict[str, Any]] = None,
) -> SB3VecEnvAdapter:
    """
    Build SB3-compatible vectorized env from PettingZoo parallel env.

    Pipeline:
      1. pettingzoo_env_to_vec_env_v1: each agent becomes a sub-env
      2. concat_vec_envs_v1: stacks into a single VecEnv (optionally parallel)
      3. SB3VecEnvAdapter: adapts API for SB3 compatibility

    Args:
      config: Simulation parameters.
      num_vec_envs: Number of env copies to run in parallel.
      num_cpus: Number of CPUs for subprocess parallelism (0 = in-process).
      env_class: PettingZoo ParallelEnv class to instantiate.
          Defaults to HousingMarketEnv. Pass HubSpokeHousingMarketEnv for
          treatment training with a hub policy.
      env_kwargs: Extra keyword arguments forwarded to env_class constructor
          (in addition to config). E.g. {"hub_policy": frozen_hub_callable}.

    Returns:
      SB3-compatible VecEnv where num_envs = num_landlords * num_vec_envs.
    """
    # Default to the standard control environment
    if env_class is None:
        env_class = HousingMarketEnv
    if env_kwargs is None:
        env_kwargs = {}

    env = env_class(config, **env_kwargs)
    vec_env = ss.pettingzoo_env_to_vec_env_v1(env)

    if num_cpus <= 1:
        # In-process: concat_vec_envs_v1 works fine with 0 or 1 cpus
        vec_env = ss.concat_vec_envs_v1(
            vec_env, num_vec_envs=num_vec_envs, num_cpus=0,
        )
    else:
        # Multiprocessing: build ProcConcatVec directly because
        # concat_vec_envs_v1 has a bug — it doesn't pass obs_space/act_space
        # to the ProcConcatVec constructor.
        import cloudpickle
        from supersuit.vector.concat_vec_env import ConcatVecEnv
        from supersuit.vector.constructors import call_wrap
        from supersuit.vector.multiproc_vec import ProcConcatVec

        # Pickle the config + constructor pipeline (not a live env) so each
        # subprocess builds a fresh env with independent rng/state.
        # Capture env_class and env_kwargs for subprocess construction.
        _cls = env_class
        _kw = env_kwargs
        def _make_fresh_vec_env(cfg=config, cls=_cls, kw=_kw):
            e = cls(cfg, **kw)
            return ss.pettingzoo_env_to_vec_env_v1(e)
        pickled_factory = cloudpickle.dumps(_make_fresh_vec_env)
        env_fns = [lambda p=pickled_factory: cloudpickle.loads(p)() for _ in range(num_vec_envs)]
        envs_per_env = getattr(vec_env, "num_envs", 1)

        # Distribute env fns across CPUs
        envs_per_cpu = (num_vec_envs + num_cpus - 1) // num_cpus
        env_cpu_div = []
        idx = 0
        while idx < num_vec_envs:
            env_cpu_div.append(env_fns[idx : idx + envs_per_cpu])
            idx += envs_per_cpu

        cat_env_fns = [call_wrap(ConcatVecEnv, chunk) for chunk in env_cpu_div]
        vec_env = ProcConcatVec(
            cat_env_fns,
            vec_env.observation_space,
            vec_env.action_space,
            num_vec_envs * envs_per_env,
            vec_env.metadata,
        )

    return SB3VecEnvAdapter(vec_env)


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """PPO training hyperparameters (separate from simulation config)."""
    episodes: int = 500
    learning_rate: float = 3e-4
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    net_arch: tuple[int, ...] = (64, 64)


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------

def train_ippo(
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    save_dir: Optional[Path] = None,
    verbose: int = 0,
    tensorboard_dir: Optional[Path] = None,
    num_vec_envs: int = 1,
    env_class: Optional[type] = None,
    env_kwargs: Optional[dict[str, Any]] = None,
    landlord_model: Optional[PPO] = None,
) -> dict:
    """
    Train an IPPO model, save it, and return metrics.

    Args:
      sim_config: Simulation/environment parameters.
      train_config: PPO hyperparameters.
      save_dir: Directory to save the trained model + config.
      verbose: SB3 verbosity level (0=silent, 1=info).
      tensorboard_dir: If provided, enable TensorBoard logging with
                       economic telemetry callback to this directory.
      env_class: PettingZoo ParallelEnv class. Defaults to HousingMarketEnv.
          Pass HubSpokeHousingMarketEnv for treatment training.
      env_kwargs: Extra kwargs for env constructor (e.g. hub_policy).
      landlord_model: Existing PPO model to continue training. If None,
          creates a new model from scratch.

    Returns:
      Dict with keys: model_path, total_timesteps, training_time_s,
                      mean_reward_per_step, total_eval_reward, landlord_model.
    """
    # Total timesteps = episodes * steps_per_episode * num_agents
    total_timesteps = (
        train_config.episodes * sim_config.num_steps * sim_config.num_landlords
    )

    # Build environment (optionally parallel)
    num_cpus = num_vec_envs if num_vec_envs > 1 else 0
    vec_env = make_env(
        sim_config,
        num_vec_envs=num_vec_envs,
        num_cpus=num_cpus,
        env_class=env_class,
        env_kwargs=env_kwargs,
    )

    # PPO with shared MLP policy across all agents
    # n_steps = episode length (one full episode per rollout)
    n_steps = sim_config.num_steps

    # Note: seed is not passed to PPO because SuperSuit's ConcatVecEnv
    # doesn't support the .seed() method that SB3 calls internally.
    # Reproducibility is handled via sim_config.seed in the env instead.
    # Enable TensorBoard logging if a directory is provided
    tb_log = str(tensorboard_dir) if tensorboard_dir else None

    # Create a new model or resume training from an existing one
    if landlord_model is None:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=train_config.learning_rate,
            n_steps=n_steps,
            batch_size=train_config.batch_size,
            n_epochs=train_config.n_epochs,
            gamma=train_config.gamma,
            verbose=verbose,
            device="cpu",
            policy_kwargs=dict(net_arch=list(train_config.net_arch)),
            tensorboard_log=tb_log,
        )
    else:
        # Continue training an existing model on the (potentially new) env
        model = landlord_model
        model.set_env(vec_env)

    # Build callback list (economic telemetry when TensorBoard is enabled)
    callbacks = []
    if tensorboard_dir is not None:
        if num_vec_envs > 1:
            print("  [warning] EconTelemetryCallback disabled with "
                  f"num_vec_envs={num_vec_envs} (subprocess mode can't "
                  "read env internals). SB3 built-in TB logging still works.")
        else:
            from src.callbacks import EconTelemetryCallback
            callbacks.append(EconTelemetryCallback(
                sim_config=sim_config,
                vec_env=vec_env,
                verbose=verbose,
            ))

    # Train
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks if callbacks else None,
    )
    training_time_s = time.perf_counter() - t0

    # Save model and config (skipped when save_dir is None, e.g. in two-level loop)
    model_path_str = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / "ippo_model"
        model.save(str(model_path))
        model_path_str = str(model_path) + ".zip"

        # REVIEW(zen): Custom text format is not machine-readable. Use JSON or dataclasses.asdict()
        # for easy reload. Current format requires manual parsing to reproduce a run.
        # Save config for reproducibility
        config_path = save_dir / "config.txt"
        with open(config_path, "w") as f:
            f.write(f"episodes={train_config.episodes}\n")
            f.write(f"learning_rate={train_config.learning_rate}\n")
            f.write(f"batch_size={train_config.batch_size}\n")
            f.write(f"n_epochs={train_config.n_epochs}\n")
            f.write(f"gamma={train_config.gamma}\n")
            f.write(f"net_arch={train_config.net_arch}\n")
            f.write(f"num_landlords={sim_config.num_landlords}\n")
            f.write(f"num_tenants={sim_config.num_tenants}\n")
            f.write(f"num_steps={sim_config.num_steps}\n")
            f.write(f"seed={sim_config.seed}\n")
            f.write(f"num_vec_envs={num_vec_envs}\n")
            f.write(f"total_timesteps={total_timesteps}\n")

    # Quick eval: run one episode and measure total reward.
    # VecEnv auto-resets on done, so we stop accumulating rewards once we
    # see the first done to avoid mixing episodes.
    max_eval_steps = sim_config.num_steps * 2
    obs = vec_env.reset()
    total_eval_reward = 0.0
    eval_steps = 0
    done = False
    while not done and eval_steps < max_eval_steps:
        action, _ = model.predict(np.asarray(obs), deterministic=True)
        obs, rewards, dones, infos = vec_env.step(action)
        eval_steps += 1

        if dones.all():
            # Use terminal rewards from infos if available (before auto-reset),
            # otherwise use the last rewards.
            total_eval_reward += float(rewards.sum())
            done = True
        else:
            total_eval_reward += float(rewards.sum())

    vec_env.close()

    # Normalize eval reward so metrics are comparable across num_vec_envs
    total_eval_reward /= num_vec_envs
    mean_reward_per_step = total_eval_reward / max(eval_steps, 1)

    return {
        "landlord_model": model,
        "model_path": model_path_str,
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_reward_per_step": round(mean_reward_per_step, 4),
        "total_eval_reward": round(total_eval_reward, 4),
    }


# ---------------------------------------------------------------------------
# Hub PPO training (single-agent, standard Gymnasium — no SuperSuit needed)
# ---------------------------------------------------------------------------

def train_hub(
    sim_config: SimulationConfig,
    frozen_landlord_policies: Union[Callable, PPO],
    total_timesteps: int,
    learning_rate: float = 3e-4,
    batch_size: int = 2048,
    save_dir: Optional[Path] = None,
    hub_model: Optional[PPO] = None,
    verbose: int = 0,
    tensorboard_dir: Optional[Path] = None,
) -> dict:
    """
    Train the Hub PPO policy against frozen landlord policies.

    The Hub is a standard single-agent RL problem using HubTrainingEnv,
    which wraps HubSpokeHousingMarketEnv and runs frozen landlords internally.

    Args:
        sim_config: Simulation / environment parameters.
        frozen_landlord_policies: Frozen landlord model or callable, passed
            directly to HubTrainingEnv.
        total_timesteps: Number of environment steps to train for.
        learning_rate: PPO learning rate.
        batch_size: PPO mini-batch size.
        save_dir: Directory to save the trained hub model. Skips save if None.
        hub_model: Existing PPO model to continue training. If None, creates
            a new model from scratch.
        verbose: SB3 verbosity level (0=silent, 1=info).
        tensorboard_dir: If provided, enable TensorBoard logging.

    Returns:
        Dict with keys: hub_model, model_path, total_timesteps,
                        training_time_s, mean_eval_reward.
    """
    from src.environment.hub_training_env import HubTrainingEnv

    # Build Hub training environment
    env = HubTrainingEnv(
        config=sim_config,
        frozen_landlord_policies=frozen_landlord_policies,
    )

    tb_log = str(tensorboard_dir) if tensorboard_dir else None

    # Create or reuse the Hub PPO model
    if hub_model is None:
        # n_steps = episode length so each rollout is one full episode
        hub_model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=sim_config.num_steps,
            batch_size=batch_size,
            gamma=0.99,
            ent_coef=0.01,  # Higher entropy for exploration of recommendation space
            verbose=verbose,
            device="cpu",
            policy_kwargs=dict(net_arch=[64, 64]),
            tensorboard_log=tb_log,
        )
    else:
        # Continue training an existing model on the new env
        hub_model.set_env(env)

    # Train
    t0 = time.perf_counter()
    hub_model.learn(total_timesteps=total_timesteps)
    training_time_s = time.perf_counter() - t0

    # Save model if directory provided
    model_path_str = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / "hub_model"
        hub_model.save(str(model_path))
        model_path_str = str(model_path) + ".zip"

    # Quick eval: run one episode and measure total Hub reward
    obs, info = env.reset()
    total_eval_reward = 0.0
    done = False
    while not done:
        action, _ = hub_model.predict(np.asarray(obs), deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_eval_reward += reward
        done = terminated or truncated

    env.close()

    return {
        "hub_model": hub_model,
        "model_path": model_path_str,
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_eval_reward": round(total_eval_reward / max(sim_config.num_steps, 1), 4),
    }
