"""
Gymnasium single-agent wrapper for Hub PPO training.

Wraps HubSpokeHousingMarketEnv to expose only the Hub's interface.
Internally runs frozen landlord policies so the Hub can be trained
as a standard single-agent RL problem.

Observation space: Box(4*N + 3) — Hub's full market view.
Action space: MultiDiscrete([5]*N) — one recommendation per landlord.
"""

from __future__ import annotations

from typing import Callable, Optional, Union

import gymnasium
import numpy as np
from numpy.typing import NDArray
from stable_baselines3 import PPO

from ..config import SimulationConfig
from .hub_spoke_env import HubSpokeHousingMarketEnv


class HubTrainingEnv(gymnasium.Env):
  """
  Single-agent Gymnasium env that exposes the Hub's interface for PPO training.

  Internally creates a HubSpokeHousingMarketEnv and runs frozen landlord
  policies each step. The Hub sees the full market state and outputs
  per-landlord recommendations. Its reward is based on landlord compliance
  and profit.

  This env passes itself as the hub_policy to the inner env, so the inner
  env calls back into this wrapper to get hub actions during its step().
  """

  metadata = {"render_modes": []}

  def __init__(
    self,
    config: Optional[SimulationConfig] = None,
    frozen_landlord_policies: Optional[
      Union[
        Callable[[str, NDArray[np.float32]], int],  # (agent_name, obs) -> action
        PPO,                                         # shared SB3 model
      ]
    ] = None,
    hub_reward_variant: Optional[str] = None,
    render_mode: Optional[str] = None,
  ):
    """
    Initialize the Hub training wrapper.

    Args:
      config: Simulation parameters. Uses defaults if None.
      frozen_landlord_policies: Either a callable (agent_name, obs) -> action,
        or a trained SB3 PPO model used for all landlords. If None, landlords
        take random actions.
      hub_reward_variant: Override the config's hub_reward_variant if provided.
      render_mode: Gymnasium render mode (unused).
    """
    super().__init__()
    self._config = config or SimulationConfig()

    # Override hub reward variant if specified
    if hub_reward_variant is not None:
      self._config.hub_reward_variant = hub_reward_variant

    N = self._config.num_landlords

    # Hub's observation and action spaces
    self.observation_space = gymnasium.spaces.Box(
      low=0.0, high=1.0, shape=(4 * N + 3,), dtype=np.float32,
    )
    self.action_space = gymnasium.spaces.MultiDiscrete([5] * N)

    # Store frozen landlord policies
    self._frozen_policies = frozen_landlord_policies

    # The current hub action (set by step(), read by the inner env's hub_policy callback)
    self._current_hub_action: NDArray[np.int64] = np.full(N, 2, dtype=np.int64)

    # Create the inner Hub-Spoke env with ourselves as the hub policy
    self._inner_env = HubSpokeHousingMarketEnv(
      config=self._config,
      hub_policy=self._hub_policy_callback,
    )
    # Skip redundant landlord obs rebuild in inner step() — we build them ourselves
    self._inner_env._skip_landlord_obs = True

  def _hub_policy_callback(self, hub_obs: NDArray[np.float32]) -> NDArray[np.int64]:
    """
    Callback used by inner env to get hub actions.

    Returns the current hub action set by the latest step() call.
    Also caches the hub observation for returning to the Hub agent.
    """
    self._last_hub_obs = hub_obs.copy()
    return self._current_hub_action

  def reset(
    self,
    seed: Optional[int] = None,
    options: Optional[dict] = None,
  ) -> tuple[NDArray[np.float32], dict]:
    """
    Reset the environment for a new episode.

    Returns:
      (hub_observation, info) tuple.
    """
    # Reset with default hub action (Hold)
    N = self._config.num_landlords
    self._current_hub_action = np.full(N, 2, dtype=np.int64)
    self._last_hub_obs = np.zeros(
      4 * N + 3, dtype=np.float32,
    )

    # Reset inner env — this triggers hub_policy_callback with initial obs
    self._inner_env.reset(seed=seed, options=options)

    info = {
      "hub_reward": 0.0,
      "compliance_rate": 0.0,
    }
    return self._last_hub_obs, info

  def step(
    self,
    hub_action: NDArray[np.int64],
  ) -> tuple[NDArray[np.float32], float, bool, bool, dict]:
    """
    Execute one Hub training step.

    1. Store hub_action for the inner env's callback
    2. Build landlord observations (inner env embeds hub recs)
    3. Run frozen landlord policies to get their actions
    4. Step inner env with landlord actions
    5. Return (hub_obs, hub_reward, terminated, truncated, info)

    Args:
      hub_action: Array of N recommendations (one per landlord), values 0-4.

    Returns:
      (hub_obs, hub_reward, terminated, truncated, info)
    """
    self._current_hub_action = np.asarray(hub_action, dtype=np.int64)

    inner_agents = self._inner_env.agents
    if not inner_agents:
      # Episode already ended — return terminal state
      return (
        self._last_hub_obs,
        0.0,
        False,
        True,
        {"hub_reward": 0.0, "compliance_rate": 0.0},
      )

    # Write the Hub's NEW recommendations into the inner env BEFORE
    # building landlord observations. Without this, landlords would see
    # the PREVIOUS step's recommendation (stale _last_hub_recommendations),
    # and compliance would be measured against the wrong action — causing
    # a one-step credit assignment mismatch in Hub PPO training.
    self._inner_env._last_hub_recommendations = self._current_hub_action.copy()

    # Build landlord observations (now embedding the CURRENT hub recs)
    landlord_obs = {}
    for i, agent in enumerate(inner_agents):
      landlord_obs[agent] = self._inner_env._get_observation(i)

    # Run frozen landlord policies to get their actions
    landlord_actions = self._get_landlord_actions(landlord_obs)

    # Step the inner env (this triggers hub_policy_callback for next obs)
    obs, rewards, terminated, truncated, infos = self._inner_env.step(landlord_actions)

    # Extract compliance data from infos
    compliance_flags = [
      infos[agent].get("complied", 0.0) for agent in infos
    ]
    compliance_rate = float(np.mean(compliance_flags)) if compliance_flags else 0.0

    # Hub reward from inner env
    hub_reward = self._inner_env._last_hub_reward

    # Check if episode is done (all agents truncated)
    any_truncated = any(truncated.values()) if truncated else False
    any_terminated = any(terminated.values()) if terminated else False

    info = {
      "hub_reward": hub_reward,
      "compliance_rate": compliance_rate,
      "landlord_rewards": rewards,
      "landlord_infos": infos,
    }

    return self._last_hub_obs, float(hub_reward), any_terminated, any_truncated, info

  def set_frozen_landlord_policies(self, policies) -> None:
    """Hot-swap the frozen landlord policies without recreating the env."""
    self._frozen_policies = policies

  def _get_landlord_actions(
    self,
    observations: dict[str, NDArray[np.float32]],
  ) -> dict[str, int]:
    """
    Query frozen landlord policies for actions given observations.

    Supports three modes:
      - None: random actions (uniform over 0-4)
      - callable: (agent_name, obs) -> action
      - PPO model: model.predict(obs, deterministic=True)
    """
    actions = {}

    if self._frozen_policies is None:
      # Random fallback — useful for initial Hub training bootstrapping
      for agent in observations:
        actions[agent] = int(np.random.randint(0, 5))

    elif hasattr(self._frozen_policies, 'predict'):
      # PPO model or pickle-safe policy wrapper — both expose predict()
      # Batch all observations into a single forward pass for efficiency
      model = self._frozen_policies
      agent_names = sorted(observations.keys())
      obs_batch = np.stack([observations[a] for a in agent_names])
      actions_batch, _ = model.predict(obs_batch, deterministic=True)
      for i, agent in enumerate(agent_names):
        actions[agent] = int(actions_batch[i])

    elif callable(self._frozen_policies):
      # Custom callable: (agent_name, obs) -> action
      for agent, obs in observations.items():
        actions[agent] = int(self._frozen_policies(agent, obs))

    else:
      raise TypeError(
        f"frozen_landlord_policies must be None, callable, or PPO model, "
        f"got {type(self._frozen_policies)}"
      )

    return actions
