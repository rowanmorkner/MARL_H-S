"""
Core IPPO training logic: environment wrappers, config, and train function.

Extracted from scripts/train_ippo.py so that training can be imported
by other callers (e.g. Modal sweep, notebooks) without going through argparse.
"""

from __future__ import annotations

import os
import time

# Prevent numpy/torch/BLAS from spawning internal threads per process.
# Even with in-process parallelism, thread contention between PPO's
# torch operations and NumPy's BLAS can cause slowdowns.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

import math

from src.config import SimulationConfig, TrainingConfig
from src.environment import HousingMarketEnv


def episodes_for_gradient_updates(
    gradient_updates: int,
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
) -> int:
    """
    Solve for `episodes` so that each policy network receives roughly
    `gradient_updates` PPO mini-batch updates across training.

    PPO does (buffer_size / batch_size) * n_epochs grad steps per rollout.
    A shared policy's buffer contains N× more transitions per step than an
    independent policy's, so shared converges in 1/N the episodes.

    Derivation (num_vec_envs and rollout_steps both cancel):
      shared:      episodes = G * batch / (N * n_epochs * num_steps)
      independent: episodes = G * batch / (n_epochs * num_steps)
    """
    batch = train_config.batch_size
    n_epochs = train_config.n_epochs
    num_steps = sim_config.num_steps
    N = sim_config.num_landlords

    denom = n_epochs * num_steps
    if sim_config.policy_mode != "independent":
        denom *= N
    return max(1, math.ceil(gradient_updates * batch / denom))


def _resolve_training_budget(
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    verbose: int = 0,
) -> TrainingConfig:
    """
    If train_config.gradient_updates is set, replace episodes with the count
    needed to hit that target for the given policy_mode. Otherwise return
    train_config unchanged.
    """
    if train_config.gradient_updates is None:
        return train_config
    from dataclasses import replace
    eps = episodes_for_gradient_updates(
        train_config.gradient_updates, sim_config, train_config,
    )
    if verbose:
        print(
            f"  [budget] gradient_updates={train_config.gradient_updates}, "
            f"policy_mode={sim_config.policy_mode}, "
            f"computed episodes={eps} (was {train_config.episodes})"
        )
    return replace(train_config, episodes=eps)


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
          Defaults to HousingMarketEnv.
      env_kwargs: Extra keyword arguments forwarded to env_class constructor.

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
# Training configuration (canonical definition in src/config.py)
# ---------------------------------------------------------------------------

from src.config import TrainingConfig  # noqa: F811 — re-export for backward compat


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
    zoo_warmstart: bool = False,
    zoo_finetune_ratio: float = 0.2,
    dashboard: Any = True,
    extra_callbacks: Optional[list] = None,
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
      env_kwargs: Extra kwargs for env constructor.
      landlord_model: Existing PPO model to continue training. If None,
          creates a new model from scratch.
      zoo_warmstart: If True, attempt to load pretrained IPPO weights from
          the model zoo, then fine-tune for zoo_finetune_ratio of the
          original episodes. Falls back to full training if zoo is empty.
      zoo_finetune_ratio: Fraction of episodes to train when warm-starting
          from zoo (default: 0.2 = 20%).

    Returns:
      Dict with keys: model_path, total_timesteps, training_time_s,
                      mean_reward_per_step, total_eval_reward, landlord_model.
      In independent mode, landlord_model and model_path are lists of length N.
    """
    # Resolve gradient_updates → episodes before either branch consumes it.
    train_config = _resolve_training_budget(sim_config, train_config, verbose=verbose)

    if sim_config.policy_mode == "independent":
        from src.training_independent import train_ippo_independent
        if zoo_warmstart and verbose:
            print("  [independent] zoo warm-start not supported; training from scratch.")
        return train_ippo_independent(
            sim_config=sim_config,
            train_config=train_config,
            save_dir=save_dir,
            verbose=verbose,
            tensorboard_dir=tensorboard_dir,
            num_vec_envs=num_vec_envs,
            env_class=env_class,
            env_kwargs=env_kwargs,
            landlord_models=(
                landlord_model if isinstance(landlord_model, list) else None
            ),
            dashboard=dashboard,
            extra_callbacks=extra_callbacks,
        )

    # Try zoo warm-start: load pretrained weights and reduce training steps
    if zoo_warmstart and landlord_model is None:
        from src.model_zoo import load_ippo_from_zoo
        zoo_model = load_ippo_from_zoo(sim_config.num_landlords)
        if zoo_model is not None:
            landlord_model = zoo_model
            original_episodes = train_config.episodes
            finetune_episodes = max(1, int(original_episodes * zoo_finetune_ratio))
            print(f"  [zoo] Warm-starting IPPO: {original_episodes} -> "
                  f"{finetune_episodes} episodes ({zoo_finetune_ratio:.0%} fine-tune)")
            train_config = TrainingConfig(
                episodes=finetune_episodes,
                learning_rate=train_config.learning_rate,
                batch_size=train_config.batch_size,
                n_epochs=train_config.n_epochs,
                gamma=train_config.gamma,
                net_arch=train_config.net_arch,
            )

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

    # PPO rollout length per update. Defaults to one full episode; longer
    # rollouts span multiple episodes and give GAE more signal when
    # per-step rewards are noisy.
    n_steps = train_config.rollout_steps or sim_config.num_steps

    # Clamp batch_size so it doesn't exceed the rollout buffer size.
    # buffer_size = n_steps * num_agents_per_env * num_vec_envs
    # (SuperSuit's pettingzoo_env_to_vec_env turns each agent into a sub-env,
    #  and concat_vec_envs stacks num_vec_envs copies.)
    n_agents = sim_config.num_landlords
    buffer_size = n_steps * n_agents * num_vec_envs
    effective_batch_size = min(train_config.batch_size, buffer_size)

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
            batch_size=effective_batch_size,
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
        if model.n_envs == vec_env.num_envs:
            model.set_env(vec_env)
        else:
            # n_envs changed (e.g. warm-start created with different parallelism).
            # SB3 requires PPO.load(path, env=) to change n_envs.
            import io
            buf = io.BytesIO()
            model.save(buf)
            buf.seek(0)
            model = PPO.load(buf, env=vec_env, device="cpu")
            model.n_steps = n_steps

    # Build callback list (economic telemetry when TensorBoard is enabled)
    callbacks = []
    if tensorboard_dir is not None:
        from src.callbacks import EconTelemetryCallback
        callbacks.append(EconTelemetryCallback(
            sim_config=sim_config,
            verbose=verbose,
        ))

    # Live dashboard callback
    if extra_callbacks:
        callbacks.extend(extra_callbacks)
        model.verbose = 0
    elif dashboard:
        from src.dashboard import DashboardCallback, SimulationDashboard
        phase_name = "Control IPPO" if env_class is None else "IPPO Training"
        if isinstance(dashboard, SimulationDashboard):
            callbacks.append(dashboard.make_callback(total_timesteps, phase_name))
        else:
            callbacks.append(DashboardCallback(
                total_timesteps=total_timesteps,
                phase_name=phase_name,
            ))
        model.verbose = 0  # Dashboard replaces SB3 output

    # Train
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks if callbacks else None,
    )
    training_time_s = time.perf_counter() - t0

    # Save model and config (skipped when save_dir is None)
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

    # Auto-populate zoo with trained IPPO (if saved to disk)
    if save_dir is not None:
        from src.model_zoo import save_to_zoo
        save_to_zoo(
            model=model, model_type="ippo",
            num_landlords=sim_config.num_landlords,
            eval_reward=total_eval_reward,
            training_steps=total_timesteps,
        )

    return {
        "landlord_model": model,
        "model_path": model_path_str,
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_reward_per_step": round(mean_reward_per_step, 4),
        "total_eval_reward": round(total_eval_reward, 4),
    }
