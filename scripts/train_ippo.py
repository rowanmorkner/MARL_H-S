#!/usr/bin/env python3
"""
Independent PPO (IPPO) training script for landlord agents.

Uses SB3 + SuperSuit to convert the PettingZoo parallel environment into
a vectorized environment suitable for SB3's PPO implementation.

SuperSuit's pettingzoo_env_to_vec_env() treats each agent as a separate
"sub-environment", so a single PPO model learns a shared policy across
all landlord agents (parameter sharing).

Usage:
  uv run python scripts/train_ippo.py --episodes 500 --save-dir models/ippo_run1
  uv run python scripts/train_ippo.py --episodes 1000 --lr 1e-4 --num-landlords 5
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import gymnasium
import numpy as np
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import SimulationConfig
from src.environment import HousingMarketEnv


class SB3VecEnvAdapter(VecEnv):
  """
  Adapter that wraps SuperSuit's MarkovVectorEnv for SB3 compatibility.

  SuperSuit's pettingzoo_env_to_vec_env_v1 returns (obs, info) tuples from
  reset(), but SB3 expects just obs. This wrapper strips the info dict.
  It also handles the step() return format differences.
  """

  def __init__(self, vec_env):
    self._vec_env = vec_env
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

  def step_wait(self):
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

  def env_is_wrapped(self, wrapper_class, indices=None):
    return [False] * self.num_envs

  def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
    """Proxy method calls to the underlying env (limited support)."""
    return [None] * self.num_envs

  def get_attr(self, attr_name, indices=None):
    """Return attribute from underlying env for each sub-env."""
    # SB3 calls get_attr("render_mode") during __init__
    if attr_name == "render_mode":
      return [None] * self.num_envs
    return [getattr(self._vec_env, attr_name, None)] * self.num_envs

  def set_attr(self, attr_name, value, indices=None):
    """Set attribute on underlying env (no-op for most attrs)."""
    pass

  def seed(self, seed: Optional[int] = None):
    """Seed is handled by the underlying PettingZoo env config."""
    pass


def make_env(config: SimulationConfig) -> SB3VecEnvAdapter:
  """
  Build SB3-compatible vectorized env from PettingZoo parallel env.

  Pipeline:
    1. pettingzoo_env_to_vec_env_v1: each agent becomes a sub-env
    2. concat_vec_envs_v1: stacks into a single VecEnv
    3. SB3VecEnvAdapter: adapts API for SB3 compatibility

  Args:
    config: Simulation parameters.

  Returns:
    SB3-compatible VecEnv where num_envs = num_landlords.
  """
  env = HousingMarketEnv(config)
  vec_env = ss.pettingzoo_env_to_vec_env_v1(env)
  vec_env = ss.concat_vec_envs_v1(vec_env, num_vec_envs=1)
  return SB3VecEnvAdapter(vec_env)


def main():
  parser = argparse.ArgumentParser(
    description="Train IPPO landlord agents on the housing market environment"
  )
  parser.add_argument(
    "--episodes",
    type=int,
    default=500,
    help="Number of training episodes (default: 500)",
  )
  parser.add_argument(
    "--lr", "--learning-rate",
    type=float,
    default=3e-4,
    help="Learning rate (default: 3e-4)",
  )
  parser.add_argument(
    "--batch-size",
    type=int,
    default=64,
    help="Mini-batch size for PPO updates (default: 64)",
  )
  parser.add_argument(
    "--save-dir",
    type=Path,
    default=project_root / "models" / "ippo_default",
    help="Directory to save trained model (default: models/ippo_default)",
  )
  parser.add_argument(
    "--num-landlords",
    type=int,
    default=5,
    help="Number of landlord agents (default: 5)",
  )
  parser.add_argument(
    "--num-tenants",
    type=int,
    default=1000,
    help="Number of tenants (default: 1000)",
  )
  parser.add_argument(
    "--num-steps",
    type=int,
    default=120,
    help="Episode length in months (default: 120)",
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed (default: 42)",
  )
  args = parser.parse_args()

  # Build config from CLI args
  config = SimulationConfig(
    num_landlords=args.num_landlords,
    num_tenants=args.num_tenants,
    num_steps=args.num_steps,
    seed=args.seed,
  )

  # Total timesteps = episodes * steps_per_episode * num_agents
  # Each "timestep" in SB3 corresponds to one agent taking one action
  total_timesteps = args.episodes * config.num_steps * config.num_landlords

  print("=" * 60)
  print("IPPO TRAINING: Housing Market Landlord Agents")
  print("=" * 60)
  print(f"\nConfig:")
  print(f"  Landlords: {config.num_landlords}")
  print(f"  Tenants: {config.num_tenants}")
  print(f"  Episode length: {config.num_steps} months")
  print(f"  Episodes: {args.episodes}")
  print(f"  Total timesteps: {total_timesteps:,}")
  print(f"  Learning rate: {args.lr}")
  print(f"  Batch size: {args.batch_size}")
  print(f"  Save dir: {args.save_dir}")
  print()

  # Build environment
  print("Building environment...")
  vec_env = make_env(config)

  # PPO with shared MLP policy across all agents
  # n_steps must be divisible by batch_size; use episode length as rollout buffer
  n_steps = config.num_steps  # collect one full episode per rollout

  # Note: seed is not passed to PPO because SuperSuit's ConcatVecEnv
  # doesn't support the .seed() method that SB3 calls internally.
  # Reproducibility is handled via config.seed in the env instead.
  model = PPO(
    "MlpPolicy",
    vec_env,
    learning_rate=args.lr,
    n_steps=n_steps,
    batch_size=args.batch_size,
    n_epochs=10,
    gamma=0.99,
    verbose=1,
    policy_kwargs=dict(net_arch=[64, 64]),
  )

  print(f"\nTraining for {total_timesteps:,} timesteps...")
  model.learn(total_timesteps=total_timesteps)

  # Save model
  args.save_dir.mkdir(parents=True, exist_ok=True)
  model_path = args.save_dir / "ippo_model"
  model.save(str(model_path))
  print(f"\nModel saved to {model_path}.zip")

  # Also save config for reproducibility
  config_path = args.save_dir / "config.txt"
  with open(config_path, "w") as f:
    f.write(f"episodes={args.episodes}\n")
    f.write(f"learning_rate={args.lr}\n")
    f.write(f"batch_size={args.batch_size}\n")
    f.write(f"num_landlords={config.num_landlords}\n")
    f.write(f"num_tenants={config.num_tenants}\n")
    f.write(f"num_steps={config.num_steps}\n")
    f.write(f"seed={config.seed}\n")
    f.write(f"total_timesteps={total_timesteps}\n")
  print(f"Config saved to {config_path}")

  vec_env.close()
  print("\nTraining complete!")


if __name__ == "__main__":
  main()
