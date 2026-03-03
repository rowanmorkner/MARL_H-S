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
from typing import Any, Optional

import numpy as np
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

from src.config import SimulationConfig
from src.environment import HousingMarketEnv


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

    Returns:
      SB3-compatible VecEnv where num_envs = num_landlords * num_vec_envs.
    """
    env = HousingMarketEnv(config)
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
        def _make_fresh_vec_env(cfg=config):
            e = HousingMarketEnv(cfg)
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
    save_dir: Path,
    verbose: int = 0,
    tensorboard_dir: Optional[Path] = None,
    num_vec_envs: int = 1,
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

    Returns:
      Dict with keys: model_path, total_timesteps, training_time_s,
                      mean_reward_per_step, total_eval_reward.
    """
    # Total timesteps = episodes * steps_per_episode * num_agents
    total_timesteps = (
        train_config.episodes * sim_config.num_steps * sim_config.num_landlords
    )

    # Build environment (optionally parallel)
    num_cpus = num_vec_envs if num_vec_envs > 1 else 0
    vec_env = make_env(sim_config, num_vec_envs=num_vec_envs, num_cpus=num_cpus)

    # PPO with shared MLP policy across all agents
    # n_steps = episode length (one full episode per rollout)
    n_steps = sim_config.num_steps

    # Note: seed is not passed to PPO because SuperSuit's ConcatVecEnv
    # doesn't support the .seed() method that SB3 calls internally.
    # Reproducibility is handled via sim_config.seed in the env instead.
    # Enable TensorBoard logging if a directory is provided
    tb_log = str(tensorboard_dir) if tensorboard_dir else None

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

    # Save model
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / "ippo_model"
    model.save(str(model_path))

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
        "model_path": str(model_path) + ".zip",
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_reward_per_step": round(mean_reward_per_step, 4),
        "total_eval_reward": round(total_eval_reward, 4),
    }
