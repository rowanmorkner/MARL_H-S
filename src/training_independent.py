"""
Independent-weights IPPO: N separate PPO policies, one per landlord.

Contrasts with the shared-weights path in `training.py` where all landlords
share one policy. Independent mode models "each landlord runs its own pricing
algorithm"; shared mode models "all landlords run the same algorithm" (the
RealPage analog).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
from pathlib import Path
from typing import Any, Optional

import gymnasium
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.utils import configure_logger, obs_as_tensor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.config import SimulationConfig, TrainingConfig
from src.training import make_env


class _StubEnv(gymnasium.Env):
    """Minimal gym env used only so each PPO sizes its policy and buffer correctly."""

    def __init__(self, obs_space, act_space):
        super().__init__()
        self.observation_space = obs_space
        self.action_space = act_space

    def reset(self, *, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}


def _stub_vec_env(obs_space, act_space, n_envs):
    return DummyVecEnv([
        (lambda os_=obs_space, as_=act_space: _StubEnv(os_, as_))
        for _ in range(n_envs)
    ])


def train_ippo_independent(
    sim_config: SimulationConfig,
    train_config: TrainingConfig,
    save_dir: Optional[Path] = None,
    verbose: int = 0,
    tensorboard_dir: Optional[Path] = None,
    num_vec_envs: int = 1,
    env_class: Optional[type] = None,
    env_kwargs: Optional[dict[str, Any]] = None,
    landlord_models: Optional[list[PPO]] = None,
    dashboard: Any = True,
    extra_callbacks: Optional[list] = None,
) -> dict:
    """
    Train N independent PPO policies against a shared housing env.

    Each landlord has its own policy network, optimizer, and rollout buffer.
    They observe the same environment but learn without parameter sharing.

    Returns the same shape dict as `train_ippo`, except `landlord_model` is a
    list[PPO] and `model_path` is a list[str].
    """
    N = sim_config.num_landlords
    n_steps = train_config.rollout_steps or sim_config.num_steps

    if extra_callbacks:
        print("  [independent] extra_callbacks is not wired in independent mode; ignoring.")
    if dashboard and verbose:
        print("  [independent] dashboard disabled in independent mode.")

    num_cpus = num_vec_envs if num_vec_envs > 1 else 0
    vec_env = make_env(
        sim_config,
        num_vec_envs=num_vec_envs,
        num_cpus=num_cpus,
        env_class=env_class,
        env_kwargs=env_kwargs,
    )
    obs_space = vec_env.observation_space
    act_space = vec_env.action_space
    per_landlord_envs = num_vec_envs

    buffer_size = n_steps * per_landlord_envs
    batch_size = max(1, min(train_config.batch_size, buffer_size))

    if landlord_models is None:
        models: list[PPO] = []
        for i in range(N):
            stub = _stub_vec_env(obs_space, act_space, per_landlord_envs)
            m = PPO(
                "MlpPolicy",
                stub,
                learning_rate=train_config.learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=train_config.n_epochs,
                gamma=train_config.gamma,
                verbose=0,
                device="cpu",
                policy_kwargs=dict(net_arch=list(train_config.net_arch)),
                tensorboard_log=str(tensorboard_dir) if tensorboard_dir else None,
            )
            models.append(m)
    else:
        assert len(landlord_models) == N, (
            f"Expected {N} landlord models, got {len(landlord_models)}"
        )
        models = landlord_models

    # Shared TB logger across all models so econ metrics and each landlord's
    # PPO-training metrics land in one run. Per-landlord entropy is logged
    # separately via EconTelemetryCallback(models=...).
    if tensorboard_dir is not None:
        tb_logger = configure_logger(
            verbose=0,
            tensorboard_log=str(tensorboard_dir),
            tb_log_name="run",
        )
        from src.callbacks import EconTelemetryCallback
        econ_cb = EconTelemetryCallback(
            sim_config=sim_config, verbose=0, models=models,
        )
        econ_cb.init_callback(models[0])
    else:
        tb_logger = Logger(folder=None, output_formats=[])
        econ_cb = None

    for m in models:
        m._logger = tb_logger

    for m in models:
        m.policy.set_training_mode(False)

    # Training budget is expressed in episodes × episode_length (transitions
    # per landlord). n_steps is the rollout length, which may differ.
    episode_len = sim_config.num_steps
    total_timesteps = train_config.episodes * episode_len * N
    total_env_steps = max(
        n_steps,
        (train_config.episodes * episode_len) // max(1, per_landlord_envs),
    )
    n_rollouts = max(1, total_env_steps // n_steps)

    t0 = time.perf_counter()
    obs = vec_env.reset()
    episode_starts = np.ones(N * per_landlord_envs, dtype=bool)

    for rollout_iter in range(n_rollouts):
        for m in models:
            m.rollout_buffer.reset()
            m.policy.set_training_mode(False)

        for _ in range(n_steps):
            actions_per_ll: list[np.ndarray] = []
            values_per_ll: list[torch.Tensor] = []
            log_probs_per_ll: list[torch.Tensor] = []
            obs_per_ll: list[np.ndarray] = []

            for i, m in enumerate(models):
                obs_i = np.asarray(obs[i::N], dtype=np.float32)
                obs_per_ll.append(obs_i)
                with torch.no_grad():
                    obs_t = obs_as_tensor(obs_i, m.device)
                    actions_t, values_t, log_probs_t = m.policy(obs_t)
                actions_per_ll.append(actions_t.cpu().numpy())
                values_per_ll.append(values_t)
                log_probs_per_ll.append(log_probs_t)

            first_dtype = actions_per_ll[0].dtype
            actions = np.empty(N * per_landlord_envs, dtype=first_dtype)
            for i in range(N):
                actions[i::N] = actions_per_ll[i]

            new_obs, rewards, dones, infos = vec_env.step(actions)

            for i, m in enumerate(models):
                acts = actions_per_ll[i]
                if isinstance(m.action_space, gymnasium.spaces.Discrete):
                    acts = acts.reshape(-1, 1)
                m.rollout_buffer.add(
                    obs_per_ll[i],
                    acts,
                    rewards[i::N],
                    episode_starts[i::N],
                    values_per_ll[i],
                    log_probs_per_ll[i],
                )

            if econ_cb is not None:
                econ_cb.locals = {"infos": infos, "rewards": rewards}
                econ_cb._on_step()

            obs = new_obs
            episode_starts = dones.copy()

        for i, m in enumerate(models):
            with torch.no_grad():
                obs_t = obs_as_tensor(
                    np.asarray(obs[i::N], dtype=np.float32), m.device,
                )
                last_values = m.policy.predict_values(obs_t)
            dones_i = episode_starts[i::N]
            m.rollout_buffer.compute_returns_and_advantage(
                last_values=last_values, dones=dones_i,
            )

        for m in models:
            m.num_timesteps += n_steps * per_landlord_envs
            m.train()

        # Flush scalars to disk once per rollout. Shared logger → one event
        # file per run (train/* keys overlay across landlords, econ/* and
        # econ/policy_entropy_landlord_i are all preserved).
        if tensorboard_dir is not None:
            tb_logger.dump(step=models[0].num_timesteps)

    training_time_s = time.perf_counter() - t0

    model_paths: list[str] = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(models):
            p = save_dir / f"ippo_landlord_{i}"
            m.save(str(p))
            model_paths.append(str(p) + ".zip")

        with open(save_dir / "config.txt", "w") as f:
            f.write("policy_mode=independent\n")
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

    # Deterministic-eval episode for the reward metric
    max_eval_steps = sim_config.num_steps * 2
    obs = vec_env.reset()
    total_eval_reward = 0.0
    eval_steps = 0
    done = False
    while not done and eval_steps < max_eval_steps:
        actions_per_ll = []
        for i, m in enumerate(models):
            obs_i = np.asarray(obs[i::N], dtype=np.float32)
            a, _ = m.predict(obs_i, deterministic=True)
            actions_per_ll.append(a)
        first_dtype = actions_per_ll[0].dtype
        actions = np.empty(N * per_landlord_envs, dtype=first_dtype)
        for i in range(N):
            actions[i::N] = actions_per_ll[i]
        obs, rewards, dones, _ = vec_env.step(actions)
        eval_steps += 1
        total_eval_reward += float(rewards.sum())
        if dones.all():
            done = True

    vec_env.close()

    total_eval_reward /= max(1, num_vec_envs)
    mean_reward_per_step = total_eval_reward / max(eval_steps, 1)

    return {
        "landlord_model": models,
        "model_path": model_paths if model_paths else None,
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_reward_per_step": round(mean_reward_per_step, 4),
        "total_eval_reward": round(total_eval_reward, 4),
    }
