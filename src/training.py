"""
Core IPPO training logic: environment wrappers, config, and train function.

Extracted from scripts/train_ippo.py so that training can be imported
by other callers (e.g. Modal sweep, notebooks) without going through argparse.
"""

from __future__ import annotations

import os
import time

# Prevent numpy/torch/BLAS from spawning internal threads per process.
# Without this, SubprocVecEnv with N workers creates N×8 threads on an
# 8-core machine, causing catastrophic contention (38x slowdown measured).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from collections.abc import Sequence
from pathlib import Path
from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

from src.config import SimulationConfig
from src.distributions import BatchedMultiCategorical
from src.environment import HousingMarketEnv


# ---------------------------------------------------------------------------
# Hub distribution speedup
# ---------------------------------------------------------------------------

def _inject_batched_distribution(hub_model: PPO) -> None:
    """Replace SB3's slow MultiCategoricalDistribution with batched version.

    SB3 creates N separate Categorical objects in a Python loop for
    MultiDiscrete([5]*N).  This replaces it with a single batched
    Categorical — ~10-17x faster for sample/log_prob/entropy.
    """
    import gymnasium
    if isinstance(hub_model.action_space, gymnasium.spaces.MultiDiscrete):
        nvec = list(hub_model.action_space.nvec)
        if len(set(nvec)) == 1:  # all sub-spaces same size
            hub_model.policy.action_dist = BatchedMultiCategorical(nvec)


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


def warm_start_landlord_model(
    control_model_path: Union[str, Path],
    treatment_env: VecEnv,
    train_config: TrainingConfig,
    sim_config: SimulationConfig,
) -> PPO:
    """
    Create a treatment landlord PPO model warm-started from control weights.

    Transfers weights from a 5-dim control model to a 6-dim treatment model,
    initializing the hub recommendation input weights to near-zero so the
    landlord starts by ignoring hub signals and gradually learns to use them.

    Args:
        control_model_path: Path to trained control IPPO model (.zip)
        treatment_env: The treatment VecEnv (6-dim obs space)
        train_config: Training hyperparameters for the new model
        sim_config: Simulation config

    Returns:
        PPO model with warm-started weights, ready for treatment training.
    """
    import torch

    # 1. Load the control model (5-dim obs space)
    control_model = PPO.load(str(control_model_path), device="cpu")

    # 2. Create a fresh PPO model with the treatment env (6-dim obs space)
    treatment_model = PPO(
        "MlpPolicy",
        treatment_env,
        learning_rate=train_config.learning_rate,
        n_steps=sim_config.num_steps,
        batch_size=train_config.batch_size,
        n_epochs=train_config.n_epochs,
        gamma=train_config.gamma,
        verbose=0,
        device="cpu",
        policy_kwargs=dict(net_arch=list(train_config.net_arch)),
    )

    # 3. Transfer weights from control -> treatment
    #
    # Control obs (5-dim): [occupancy, rent, expiry, market_mean, vacancy]
    # Treatment obs depends on hub_info_advantage:
    #   True  (4-dim): [occupancy, rent, expiry, hub_rec]
    #   False (6-dim): [occupancy, rent, expiry, market_mean, vacancy, hub_rec]
    #
    # For the first Linear layer, we copy matching columns and zero-init new ones.
    control_params = dict(control_model.policy.named_parameters())
    treatment_params = dict(treatment_model.policy.named_parameters())

    with torch.no_grad():
        for name, treatment_param in treatment_params.items():
            if name not in control_params:
                continue  # skip parameters that don't exist in control model

            control_param = control_params[name]

            if control_param.shape == treatment_param.shape:
                # Same shape: copy directly (all layers except first Linear weight)
                treatment_param.copy_(control_param)
            elif (
                control_param.dim() == 2
                and treatment_param.dim() == 2
                and control_param.shape[0] == treatment_param.shape[0]
            ):
                # First layer weight: input dim changed between control and treatment.
                ctrl_in = control_param.shape[1]   # 5 (control obs dim)
                treat_in = treatment_param.shape[1]

                if treat_in > ctrl_in:
                    # 6-dim treatment (info_advantage=False): copy all 5, zero-init hub_rec column
                    treatment_param[:, :ctrl_in].copy_(control_param)
                    treatment_param[:, ctrl_in:].zero_()
                elif treat_in < ctrl_in:
                    # 4-dim treatment (info_advantage=True): copy first 3 private-data columns
                    # (occupancy, rent, expiry), zero-init hub_rec column.
                    # Columns 3-4 of control (market_mean, vacancy) are dropped.
                    private_cols = min(treat_in - 1, ctrl_in)  # 3 private dims
                    treatment_param[:, :private_cols].copy_(control_param[:, :private_cols])
                    treatment_param[:, private_cols:].zero_()  # hub_rec column
            else:
                # Unexpected shape mismatch -- skip with a warning
                print(f"  [warm_start] Shape mismatch for {name}: "
                      f"control={control_param.shape}, "
                      f"treatment={treatment_param.shape}. "
                      f"Skipping (using random init).")

    return treatment_model


class _PickleSafeHubPolicy:
    """Pickle-safe hub policy that serializes model weights as bytes.

    The live PPO model contains SynchronizedArray objects (from its rollout
    buffers) that cannot be pickled for subprocess-based vectorized envs.
    This class stores the model weights as a bytes buffer and lazily
    reconstructs a lightweight PPO model on first call in each process.
    """

    def __init__(self, hub_model: PPO, num_landlords: int):
        import io
        self._num_landlords = num_landlords

        # Save model to a temp file, then read back as bytes.
        # We move the policy to CPU before saving so subprocesses can
        # load without initializing CUDA (forked processes can't re-init).
        original_device = hub_model.device
        hub_model.policy.to("cpu")
        hub_model.device = "cpu"  # type: ignore[assignment]
        buf = io.BytesIO()
        hub_model.save(buf)
        self._model_bytes = buf.getvalue()
        # Restore original device
        hub_model.policy.to(original_device)
        hub_model.device = original_device  # type: ignore[assignment]

        # Cache for the loaded model (populated lazily per-process)
        self._model: Optional[PPO] = None

    def _ensure_loaded(self) -> PPO:
        if self._model is None:
            import io
            buf = io.BytesIO(self._model_bytes)
            self._model = PPO.load(buf, device="cpu")
            self._model.policy.set_training_mode(False)
        return self._model

    def __call__(self, hub_obs: np.ndarray) -> np.ndarray:
        model = self._ensure_loaded()
        action, _ = model.predict(hub_obs, deterministic=True)
        return np.asarray(action, dtype=np.int64)

    def __getstate__(self):
        # Exclude the cached model from pickling
        state = self.__dict__.copy()
        state["_model"] = None
        return state


def create_frozen_hub_policy(
    hub_model: PPO,
    num_landlords: int,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Create a frozen hub policy callable for HubSpokeHousingMarketEnv.

    Returns a callable matching the hub_policy signature:
        (hub_obs: NDArray[float32]) -> NDArray[int64] of shape (num_landlords,)

    The returned object is pickle-safe: it serializes the model weights as
    bytes so it can be sent to subprocess-based vectorized environments
    without hitting SynchronizedArray pickling errors.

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

    return _PickleSafeHubPolicy(hub_model, num_landlords)


class _PickleSafeIPPOPolicy:
    """Pickle-safe frozen IPPO policy for use inside env step loops.

    The live PPO model contains SynchronizedArray objects (from its rollout
    buffers) that cannot be pickled. This class stores the model weights as
    a bytes buffer and lazily reconstructs a lightweight PPO model on first
    call.

    Uses direct torch forward pass instead of SB3's predict() wrapper for
    ~4x faster inference (0.07ms vs 0.30ms per batch-10 call).
    """

    def __init__(self, ippo_model: PPO):
        import io

        # Save model to bytes for pickle-safe transport.
        original_device = ippo_model.device
        ippo_model.policy.to("cpu")
        ippo_model.device = "cpu"  # type: ignore[assignment]
        buf = io.BytesIO()
        ippo_model.save(buf)
        self._model_bytes = buf.getvalue()
        # Restore original device
        ippo_model.policy.to(original_device)
        ippo_model.device = original_device  # type: ignore[assignment]

        # Cache for the loaded policy (populated lazily per-process)
        self._policy = None

    def _ensure_loaded(self):
        if self._policy is None:
            import io
            import torch
            buf = io.BytesIO(self._model_bytes)
            model = PPO.load(buf, device="cpu")
            model.policy.set_training_mode(False)
            self._policy = model.policy
            self._torch = torch
        return self._policy

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        policy = self._ensure_loaded()
        torch = self._torch
        obs_tensor = torch.as_tensor(observation, dtype=torch.float32)
        with torch.no_grad():
            features = policy.extract_features(obs_tensor, policy.pi_features_extractor)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            logits = policy.action_net(latent_pi)
            if deterministic:
                actions = logits.argmax(dim=-1).numpy()
            else:
                actions = torch.distributions.Categorical(logits=logits).sample().numpy()
        return actions, None

    def __getstate__(self):
        # Exclude cached policy from pickling
        state = self.__dict__.copy()
        state["_policy"] = None
        state["_torch"] = None
        return state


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
    dashboard: bool = True,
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
          Pass HubSpokeHousingMarketEnv for treatment training.
      env_kwargs: Extra kwargs for env constructor (e.g. hub_policy).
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
    """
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
    # Use in-process parallelism for hub-spoke envs (avoids pickling hub_policy
    # through subprocesses, which adds model serialization overhead per worker)
    if env_kwargs and "hub_policy" in env_kwargs and env_kwargs["hub_policy"] is not None:
        num_cpus = 0  # Force in-process — no subprocess pickle issues
    else:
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

    # Live dashboard callback
    if extra_callbacks:
        callbacks.extend(extra_callbacks)
        model.verbose = 0
    elif dashboard:
        from src.dashboard import DashboardCallback
        phase_name = "Control IPPO" if env_class is None else "IPPO Training"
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
    num_vec_envs: int = 1,
    hub_policy_kwargs: Optional[dict] = None,
    callback: Optional[Any] = None,
    device: str = "cpu",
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
        num_vec_envs: Number of parallel HubTrainingEnv copies via DummyVecEnv.
            Uses DummyVecEnv (not SubprocVecEnv) because frozen_landlord_policies
            may contain unpicklable PPO models with SynchronizedArray objects.

    Returns:
        Dict with keys: hub_model, model_path, total_timesteps,
                        training_time_s, mean_eval_reward.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from src.environment.hub_training_env import HubTrainingEnv

    # Build Hub training environment (optionally vectorized)
    # Use SubprocVecEnv for actual parallelism. The frozen landlord
    # policies are wrapped in _PickleSafeIPPOPolicy so they can be
    # pickled and sent to subprocesses.
    if num_vec_envs > 1:
        safe_policies = frozen_landlord_policies
        if isinstance(frozen_landlord_policies, PPO):
            safe_policies = _PickleSafeIPPOPolicy(frozen_landlord_policies)
        env_fns = [
            lambda: HubTrainingEnv(
                config=sim_config,
                frozen_landlord_policies=safe_policies,
            )
            for _ in range(num_vec_envs)
        ]
        env = SubprocVecEnv(env_fns)
    else:
        env = HubTrainingEnv(
            config=sim_config,
            frozen_landlord_policies=frozen_landlord_policies,
        )

    # Allow multi-threaded PyTorch for attention forward/backward pass.
    import torch
    torch.set_num_threads(max(4, os.cpu_count() // 4))

    tb_log = str(tensorboard_dir) if tensorboard_dir else None

    # Clamp batch_size so it doesn't exceed the rollout buffer size
    buffer_size = sim_config.num_steps * (num_vec_envs if num_vec_envs > 1 else 1)
    effective_batch_size = min(batch_size, buffer_size)

    # Create or reuse the Hub PPO model
    if hub_model is None:
        _policy_kwargs = hub_policy_kwargs or dict(net_arch=[64, 64])
        # n_steps = episode length so each rollout is one full episode
        hub_model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=sim_config.num_steps,
            batch_size=effective_batch_size,
            gamma=0.99,
            ent_coef=0.01,  # Higher entropy for exploration of recommendation space
            verbose=verbose,
            device=device,
            policy_kwargs=_policy_kwargs,
            tensorboard_log=tb_log,
        )
        _inject_batched_distribution(hub_model)
    else:
        # Continue training an existing model on the new env
        hub_model.set_env(env)

    # Train
    t0 = time.perf_counter()
    hub_model.learn(total_timesteps=total_timesteps, callback=callback)
    training_time_s = time.perf_counter() - t0

    # Save model if directory provided
    model_path_str = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / "hub_model"
        hub_model.save(str(model_path))
        model_path_str = str(model_path) + ".zip"

    # Quick eval: run one episode and measure total Hub reward.
    # Use a separate single env for evaluation (DummyVecEnv returns arrays).
    eval_env = HubTrainingEnv(
        config=sim_config,
        frozen_landlord_policies=frozen_landlord_policies,
    )
    obs, info = eval_env.reset()
    total_eval_reward = 0.0
    done = False
    while not done:
        action, _ = hub_model.predict(np.asarray(obs), deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        total_eval_reward += reward
        done = terminated or truncated

    eval_env.close()
    env.close()

    return {
        "hub_model": hub_model,
        "model_path": model_path_str,
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_eval_reward": round(total_eval_reward / max(sim_config.num_steps, 1), 4),
    }


# ---------------------------------------------------------------------------
# Direct hub pricing (single-agent, no landlord policies)
# ---------------------------------------------------------------------------

def train_hub_direct(
    sim_config: SimulationConfig,
    total_timesteps: int,
    learning_rate: float = 3e-4,
    batch_size: int = 2048,
    save_dir: Optional[Path] = None,
    hub_model: Optional[PPO] = None,
    verbose: int = 0,
    tensorboard_dir: Optional[Path] = None,
    num_vec_envs: int = 1,
    hub_policy_kwargs: Optional[dict] = None,
    dashboard: bool = True,
    device: str = "cpu",
) -> dict:
    """
    Train a hub that directly controls all landlord prices.

    No landlord policies — the hub's actions are applied as price multipliers
    directly. Reward is total market profit. This models the RealPage mechanism
    where a single algorithm sets prices for all subscribers.

    Args:
        sim_config: Simulation / environment parameters.
        total_timesteps: Number of environment steps to train for.
        learning_rate: PPO learning rate.
        batch_size: PPO mini-batch size.
        save_dir: Directory to save the trained hub model. Skips save if None.
        hub_model: Existing PPO model to continue training. If None, creates new.
        verbose: SB3 verbosity level (0=silent, 1=info).
        tensorboard_dir: If provided, enable TensorBoard logging.
        num_vec_envs: Number of parallel env copies via DummyVecEnv.
        hub_policy_kwargs: SB3 policy_kwargs for the hub model.

    Returns:
        Dict with keys: hub_model, model_path, total_timesteps,
                        training_time_s, mean_eval_reward, eval_mean_price.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from src.environment.hub_direct_env import HubDirectPricingEnv

    if num_vec_envs > 1:
        env_fns = [
            lambda: HubDirectPricingEnv(config=sim_config)
            for _ in range(num_vec_envs)
        ]
        env = SubprocVecEnv(env_fns)
    else:
        env = HubDirectPricingEnv(config=sim_config)

    # Allow multi-threaded PyTorch for attention forward/backward pass.
    # Workers inherit OMP_NUM_THREADS=1; the main process can safely use
    # more threads since rollout collection and gradient updates are sequential.
    import torch
    torch.set_num_threads(max(4, os.cpu_count() // 4))

    tb_log = str(tensorboard_dir) if tensorboard_dir else None

    buffer_size = sim_config.num_steps * (num_vec_envs if num_vec_envs > 1 else 1)
    effective_batch_size = min(batch_size, buffer_size)

    if hub_model is None:
        _policy_kwargs = hub_policy_kwargs or dict(net_arch=[64, 64])
        hub_model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=sim_config.num_steps,
            batch_size=effective_batch_size,
            gamma=0.99,
            ent_coef=0.01,
            verbose=verbose,
            device=device,
            policy_kwargs=_policy_kwargs,
            tensorboard_log=tb_log,
        )
        _inject_batched_distribution(hub_model)
    else:
        hub_model.set_env(env)

    # Dashboard callback
    _hub_direct_cb = None
    if dashboard:
        from src.dashboard import DashboardCallback
        _hub_direct_cb = DashboardCallback(
            total_timesteps=total_timesteps,
            phase_name="Direct Hub Pricing",
        )
        hub_model.verbose = 0

    t0 = time.perf_counter()
    hub_model.learn(total_timesteps=total_timesteps, callback=_hub_direct_cb)
    training_time_s = time.perf_counter() - t0

    model_path_str = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / "hub_model"
        hub_model.save(str(model_path))
        model_path_str = str(model_path) + ".zip"

    # Eval: one episode
    eval_env = HubDirectPricingEnv(config=sim_config)
    obs, info = eval_env.reset()
    total_eval_reward = 0.0
    mean_prices: list[float] = []
    done = False
    while not done:
        action, _ = hub_model.predict(np.asarray(obs), deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        total_eval_reward += reward
        mean_prices.append(info.get("mean_price", 0.0))
        done = terminated or truncated

    eval_env.close()
    env.close()

    eval_mean_price = float(np.mean(mean_prices)) if mean_prices else 0.0

    return {
        "hub_model": hub_model,
        "model_path": model_path_str,
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_eval_reward": round(total_eval_reward / max(sim_config.num_steps, 1), 4),
        "eval_mean_price": round(eval_mean_price, 2),
    }


# ---------------------------------------------------------------------------
# Partial adoption hub pricing (hub controls K of N, rest use frozen IPPO)
# ---------------------------------------------------------------------------

def train_hub_partial(
    sim_config: SimulationConfig,
    frozen_ippo_path: Optional[Union[str, Path]] = None,
    total_timesteps: int = 100_000,
    num_adopted: Optional[int] = None,
    learning_rate: float = 3e-4,
    batch_size: int = 2048,
    save_dir: Optional[Path] = None,
    hub_model: Optional[PPO] = None,
    verbose: int = 0,
    tensorboard_dir: Optional[Path] = None,
    num_vec_envs: int = 1,
    hub_policy_kwargs: Optional[dict] = None,
    frozen_ippo_policy: Optional[_PickleSafeIPPOPolicy] = None,
    callback: Optional[Any] = None,
    device: str = "cpu",
) -> dict:
    """
    Train a hub that controls K of N landlords, with the rest using frozen IPPO.

    Models partial RealPage adoption: the hub optimizes prices for its
    subscribers while independent landlords compete using the control policy.

    Args:
        sim_config: Simulation config (num_landlords = total N).
        frozen_ippo_path: Path to trained control IPPO model (.zip).
            Mutually exclusive with frozen_ippo_policy.
        total_timesteps: Number of environment steps to train for.
        num_adopted: Number of hub-controlled landlords (K). Defaults to N//2.
        learning_rate: PPO learning rate.
        batch_size: PPO mini-batch size.
        save_dir: Directory to save the trained hub model.
        hub_model: Existing PPO model to continue training.
        verbose: SB3 verbosity level.
        tensorboard_dir: TensorBoard logging directory.
        num_vec_envs: Number of parallel env copies via DummyVecEnv.
        hub_policy_kwargs: SB3 policy_kwargs for the hub model.
        frozen_ippo_policy: Pre-built pickle-safe IPPO policy object.
            Alternative to frozen_ippo_path for use in alternating training.

    Returns:
        Dict with keys: hub_model, model_path, total_timesteps,
                        training_time_s, mean_eval_reward,
                        eval_adopted_mean_price, eval_independent_mean_price.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from src.environment.hub_partial_env import HubPartialAdoptionEnv

    N = sim_config.num_landlords
    K = num_adopted if num_adopted is not None else N // 2

    # Load frozen IPPO for independent landlords and wrap for pickle safety
    if frozen_ippo_policy is not None:
        safe_ippo = frozen_ippo_policy
    elif frozen_ippo_path is not None:
        frozen_ippo = PPO.load(str(frozen_ippo_path), device="cpu")
        freeze_policy(frozen_ippo)
        safe_ippo = _PickleSafeIPPOPolicy(frozen_ippo)
    else:
        raise ValueError("Must provide either frozen_ippo_path or frozen_ippo_policy")

    if num_vec_envs > 1:
        env_fns = [
            lambda ippo=safe_ippo: HubPartialAdoptionEnv(
                config=sim_config,
                frozen_ippo=ippo,
                num_adopted=K,
            )
            for _ in range(num_vec_envs)
        ]
        env = SubprocVecEnv(env_fns)
    else:
        env = HubPartialAdoptionEnv(
            config=sim_config,
            frozen_ippo=safe_ippo,
            num_adopted=K,
        )

    # Allow multi-threaded PyTorch for attention forward/backward pass.
    import torch
    torch.set_num_threads(max(4, os.cpu_count() // 4))

    tb_log = str(tensorboard_dir) if tensorboard_dir else None

    buffer_size = sim_config.num_steps * (num_vec_envs if num_vec_envs > 1 else 1)
    effective_batch_size = min(batch_size, buffer_size)

    if hub_model is None:
        _policy_kwargs = hub_policy_kwargs or dict(net_arch=[64, 64])
        hub_model = PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=sim_config.num_steps,
            batch_size=effective_batch_size,
            gamma=0.99,
            ent_coef=0.01,
            verbose=verbose,
            device=device,
            policy_kwargs=_policy_kwargs,
            tensorboard_log=tb_log,
        )
        _inject_batched_distribution(hub_model)
    else:
        hub_model.set_env(env)

    t0 = time.perf_counter()
    hub_model.learn(total_timesteps=total_timesteps, callback=callback)
    training_time_s = time.perf_counter() - t0

    model_path_str = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / "hub_model"
        hub_model.save(str(model_path))
        model_path_str = str(model_path) + ".zip"

    # Eval: one episode
    eval_env = HubPartialAdoptionEnv(
        config=sim_config,
        frozen_ippo=safe_ippo,
        num_adopted=K,
    )
    obs, info = eval_env.reset()
    total_eval_reward = 0.0
    adopted_prices: list[float] = []
    independent_prices: list[float] = []
    done = False
    while not done:
        action, _ = hub_model.predict(np.asarray(obs), deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        total_eval_reward += reward
        adopted_prices.append(info.get("adopted_mean_price", 0.0))
        independent_prices.append(info.get("independent_mean_price", 0.0))
        done = terminated or truncated

    eval_env.close()
    env.close()

    eval_adopted = float(np.mean(adopted_prices)) if adopted_prices else 0.0
    eval_independent = float(np.mean(independent_prices)) if independent_prices else 0.0

    return {
        "hub_model": hub_model,
        "model_path": model_path_str,
        "total_timesteps": total_timesteps,
        "training_time_s": round(training_time_s, 2),
        "mean_eval_reward": round(total_eval_reward / max(sim_config.num_steps, 1), 4),
        "eval_adopted_mean_price": round(eval_adopted, 2),
        "eval_independent_mean_price": round(eval_independent, 2),
    }


# ---------------------------------------------------------------------------
# Partial adoption two-level alternating optimization
# ---------------------------------------------------------------------------

def _evaluate_partial_epoch(
    config: SimulationConfig,
    hub_model: PPO,
    ippo_model: PPO,
    num_adopted: int,
) -> dict:
    """
    Run one evaluation episode with frozen hub + frozen IPPO to collect
    price, vacancy, and profit metrics for partial adoption.

    Returns dict with mean_price, price_cv, adopted_mean_price,
    independent_mean_price, price_spread, vacancy_rate, hhi,
    independent_reward_std.
    """
    from src.environment.hub_partial_env import HubPartialAdoptionEnv

    N = config.num_landlords
    K = num_adopted
    units = config.units_per_landlord

    # Freeze both models for deterministic eval
    freeze_policy(hub_model)
    freeze_policy(ippo_model)

    env = HubPartialAdoptionEnv(
        config=config, frozen_ippo=ippo_model, num_adopted=K,
    )
    obs, _ = env.reset()

    step_prices: list[NDArray] = []
    adopted_prices_per_step: list[float] = []
    independent_prices_per_step: list[float] = []

    done = False
    while not done:
        action, _ = hub_model.predict(np.asarray(obs), deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        step_prices.append(env._prices.copy())
        adopted_prices_per_step.append(float(np.mean(env._prices[:K])))
        independent_prices_per_step.append(float(np.mean(env._prices[K:])))

        done = terminated or truncated

    # Mean price across all steps
    mean_price = float(np.mean([np.mean(p) for p in step_prices]))

    # Price CV: average cross-landlord dispersion
    price_cvs = []
    for p in step_prices:
        m = float(np.mean(p))
        if m > 0:
            price_cvs.append(float(np.std(p) / m))
    price_cv = float(np.mean(price_cvs)) if price_cvs else 0.0

    adopted_mean = float(np.mean(adopted_prices_per_step))
    indep_mean = float(np.mean(independent_prices_per_step))
    price_spread = (adopted_mean - indep_mean) / max(indep_mean, 1.0)

    # Per-landlord profit in final step (for reward std)
    result = env._last_result
    assert result is not None
    costs = config.marginal_cost * units
    per_ll_profit = result.revenue - costs

    # Independent landlords' profit std
    indep_profit_std = float(np.std(per_ll_profit[K:]))

    vacancy_rate = float(result.vacancies / config.num_tenants)

    # HHI based on occupancy market shares
    occupied = result.occupancy * units
    total_occupied = float(np.sum(occupied))
    if total_occupied > 0:
        shares = occupied / total_occupied
        hhi = float(np.sum(shares ** 2))
    else:
        hhi = 1.0 / N

    env.close()

    # Thaw models so they can be trained in the next epoch
    thaw_policy(hub_model)
    thaw_policy(ippo_model)

    return {
        "mean_price": round(mean_price, 2),
        "price_cv": round(price_cv, 4),
        "adopted_mean_price": round(adopted_mean, 2),
        "independent_mean_price": round(indep_mean, 2),
        "price_spread": round(price_spread, 4),
        "vacancy_rate": round(vacancy_rate, 4),
        "hhi": round(hhi, 4),
        "independent_reward_std": round(indep_profit_std, 4),
    }


def train_partial_two_level(
    sim_config: SimulationConfig,
    control_model_path: Union[str, Path],
    num_adopted: int,
    save_dir: Path,
    outer_epochs: int = 10,
    ippo_steps: int = 100_000,
    hub_steps: int = 100_000,
    ippo_lr: float = 3e-4,
    hub_lr: float = 3e-4,
    batch_size: int = 2048,
    num_envs: int = 8,
    hub_num_envs: Optional[int] = None,
    tensorboard_dir: Optional[Path] = None,
    hub_policy_kwargs: Optional[dict] = None,
    convergence_window: int = 5,
    reward_var_threshold: float = 0.01,
    price_cv_threshold: float = 0.02,
    verbose: int = 1,
    device: str = "cpu",
) -> dict:
    """
    Alternating optimization for partial adoption: hub + independent IPPO.

    For each outer epoch:
      Phase A: Freeze hub -> train independent IPPO landlords
      Phase B: Freeze IPPO -> train hub (partial adoption)
      Evaluate, log metrics, check convergence

    Args:
        sim_config: Simulation parameters.
        control_model_path: Path to pre-trained control IPPO (.zip) used to
            initialize independent landlords.
        num_adopted: Number of hub-controlled landlords (K).
        save_dir: Directory for checkpoints and logs.
        outer_epochs: Max alternating epochs.
        ippo_steps: Timesteps per IPPO training phase.
        hub_steps: Timesteps per hub training phase.
        ippo_lr: Learning rate for independent IPPO.
        hub_lr: Learning rate for hub PPO.
        batch_size: Mini-batch size for both PPO models.
        num_envs: Number of parallel environment copies for IPPO.
        hub_num_envs: Parallel env copies for hub training. Defaults to num_envs.
            Hub envs are lightweight (single-agent), so this can be set much
            higher than num_envs to compensate for lack of agent-level parallelism.
        tensorboard_dir: Optional TensorBoard logging directory.
        hub_policy_kwargs: SB3 policy_kwargs for the hub model.
        convergence_window: Epochs for convergence checks.
        reward_var_threshold: Convergence threshold for reward variance.
        price_cv_threshold: Convergence threshold for price CV.
        verbose: SB3 verbosity (0=silent, 1=info).

    Returns:
        Dict with hub_model, ippo_model, training_log, converged,
        converge_reason, total_time_s.
    """
    import json
    from dataclasses import asdict

    from src.environment.partial_ippo_env import PartialAdoptionIPPOEnv

    save_dir.mkdir(parents=True, exist_ok=True)

    N = sim_config.num_landlords
    K = num_adopted
    n_indep = N - K
    n_steps = sim_config.num_steps

    # Print configuration summary
    print("=" * 60)
    print("PARTIAL ADOPTION: TWO-LEVEL ALTERNATING OPTIMIZATION")
    print("=" * 60)
    print(f"\nMarket: {N} landlords ({K} adopted, {n_indep} independent), "
          f"{sim_config.num_tenants} tenants, {n_steps} months/episode")
    print(f"\nTraining:")
    print(f"  Outer epochs: {outer_epochs}")
    print(f"  IPPO steps/epoch: {ippo_steps:,}")
    print(f"  Hub steps/epoch: {hub_steps:,}")
    print(f"  IPPO LR: {ippo_lr}  |  Hub LR: {hub_lr}")
    print(f"  Batch size: {batch_size}")
    print(f"  Parallel envs: {num_envs}")
    print(f"  Save dir: {save_dir}")
    print(f"\nConvergence: window={convergence_window}, "
          f"reward_var<{reward_var_threshold}, "
          f"price_cv<{price_cv_threshold}")
    print()

    # Save full config
    config_dict = {
        "simulation": asdict(sim_config),
        "training": {
            "outer_epochs": outer_epochs,
            "ippo_steps": ippo_steps,
            "hub_steps": hub_steps,
            "ippo_lr": ippo_lr,
            "hub_lr": hub_lr,
            "batch_size": batch_size,
            "num_envs": num_envs,
            "num_adopted": K,
        },
        "convergence": {
            "window": convergence_window,
            "reward_var_threshold": reward_var_threshold,
            "price_cv_threshold": price_cv_threshold,
        },
    }
    with open(save_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2, default=str)

    # -----------------------------------------------------------------------
    # 1. Initialize policies (zoo warm-start if available)
    # -----------------------------------------------------------------------
    from src.model_zoo import load_ippo_from_zoo, load_hub_from_zoo, save_to_zoo

    # Try zoo warm-start for hub model
    hub_model: Optional[PPO] = load_hub_from_zoo(
        target_k=K, target_n=N, sim_config=sim_config,
        model_type="hub_partial", hub_policy_kwargs=hub_policy_kwargs,
    )
    if hub_model is not None:
        print("  Hub warm-started from zoo")
    else:
        print("  Hub: training from scratch (no zoo match)")

    # IPPO: use control model (already trained for this market)
    ippo_model = PPO.load(str(control_model_path), device="cpu")

    training_log: list[dict] = []
    converged = False
    converge_reason = ""

    total_start = time.perf_counter()

    # -----------------------------------------------------------------------
    # 2. Alternating optimization loop
    # -----------------------------------------------------------------------
    from src.dashboard import DashboardCallback

    for epoch in range(outer_epochs):
        epoch_start = time.perf_counter()

        # Last epoch's metrics for dashboard display
        last_epoch_metrics = training_log[-1] if training_log else {}

        # -------------------------------------------------------------------
        # 2a. PHASE A: Freeze hub -> train independent IPPO
        # -------------------------------------------------------------------

        # Build frozen hub callable (None on first epoch -> hold action)
        frozen_hub_callable = None
        if hub_model is not None:
            freeze_policy(hub_model)
            frozen_hub_callable = _PickleSafeHubPolicy(hub_model, K)
            thaw_policy(hub_model)

        # Thaw IPPO so it can be trained
        thaw_policy(ippo_model)

        # Build PartialAdoptionIPPOEnv for IPPO training
        vec_env = make_env(
            sim_config,
            num_vec_envs=num_envs,
            num_cpus=num_envs,  # SubprocVecEnv (hub policy is pickle-safe)
            env_class=PartialAdoptionIPPOEnv,
            env_kwargs={
                "frozen_hub_policy": frozen_hub_callable,
                "num_adopted": K,
            },
        )

        # Compute correct buffer_size for N-K agents
        buffer_size = n_steps * n_indep * num_envs
        effective_batch_size = min(batch_size, buffer_size)

        # Set up or reuse IPPO model
        if ippo_model.n_envs == vec_env.num_envs:
            ippo_model.set_env(vec_env)
        else:
            import io
            buf = io.BytesIO()
            ippo_model.save(buf)
            buf.seek(0)
            ippo_model = PPO.load(buf, env=vec_env, device="cpu")
            ippo_model.n_steps = n_steps

        # Ensure batch_size is correct for this buffer
        ippo_model.batch_size = effective_batch_size
        ippo_model.verbose = 0  # Dashboard replaces SB3 output

        phase_a_dashboard = DashboardCallback(
            total_timesteps=ippo_steps,
            phase_name="Phase A: Independent IPPO",
            epoch_num=epoch + 1,
            total_epochs=outer_epochs,
            epoch_metrics=last_epoch_metrics,
        )

        t_ippo_start = time.perf_counter()
        ippo_model.learn(total_timesteps=ippo_steps, callback=phase_a_dashboard)
        ippo_time = time.perf_counter() - t_ippo_start

        vec_env.close()

        # Save IPPO checkpoint
        ippo_model.save(str(save_dir / f"ippo_epoch_{epoch}"))

        # -------------------------------------------------------------------
        # 2b. PHASE B: Freeze IPPO -> train hub
        # -------------------------------------------------------------------

        # Create pickle-safe frozen IPPO for hub training
        freeze_policy(ippo_model)
        safe_ippo = _PickleSafeIPPOPolicy(ippo_model)
        thaw_policy(ippo_model)

        # Thaw hub model for training
        if hub_model is not None:
            thaw_policy(hub_model)

        phase_b_dashboard = DashboardCallback(
            total_timesteps=hub_steps,
            phase_name="Phase B: Hub Pricing",
            epoch_num=epoch + 1,
            total_epochs=outer_epochs,
            epoch_metrics=last_epoch_metrics,
        )

        hub_results = train_hub_partial(
            sim_config=sim_config,
            frozen_ippo_policy=safe_ippo,
            total_timesteps=hub_steps,
            num_adopted=K,
            learning_rate=hub_lr,
            batch_size=batch_size,
            save_dir=None,  # Skip per-epoch saves
            hub_model=hub_model,
            verbose=0,
            tensorboard_dir=tensorboard_dir,
            num_vec_envs=hub_num_envs or num_envs,
            hub_policy_kwargs=hub_policy_kwargs,
            callback=phase_b_dashboard,
            device=device,
        )
        hub_model = hub_results["hub_model"]

        # Save hub checkpoint
        hub_model.save(str(save_dir / f"hub_epoch_{epoch}"))

        # -------------------------------------------------------------------
        # 2c. Evaluate epoch
        # -------------------------------------------------------------------
        epoch_metrics = _evaluate_partial_epoch(
            sim_config, hub_model, ippo_model, K,
        )

        epoch_time = time.perf_counter() - epoch_start
        epoch_record = {
            "outer_epoch": epoch,
            "ippo_training_time_s": round(ippo_time, 2),
            "hub_mean_reward": hub_results["mean_eval_reward"],
            "hub_training_time_s": hub_results["training_time_s"],
            "mean_price": epoch_metrics["mean_price"],
            "price_cv": epoch_metrics["price_cv"],
            "adopted_mean_price": epoch_metrics["adopted_mean_price"],
            "independent_mean_price": epoch_metrics["independent_mean_price"],
            "price_spread": epoch_metrics["price_spread"],
            "vacancy_rate": epoch_metrics["vacancy_rate"],
            "hhi": epoch_metrics["hhi"],
            "independent_reward_std": epoch_metrics["independent_reward_std"],
            "epoch_time_s": round(epoch_time, 2),
        }
        training_log.append(epoch_record)

        # Rich epoch summary
        from rich.console import Console
        from rich.table import Table as RichTable
        _console = Console()
        summary = RichTable(
            title=f"[bold]Epoch {epoch + 1}/{outer_epochs} Summary[/]",
            show_edge=True, border_style="green", padding=(0, 1),
        )
        summary.add_column("Metric", style="bold")
        summary.add_column("Value", justify="right")
        summary.add_row("Adopted Price", f"${epoch_metrics['adopted_mean_price']:,.2f}")
        summary.add_row("Independent Price", f"${epoch_metrics['independent_mean_price']:,.2f}")
        summary.add_row("Price Spread", f"{epoch_metrics['price_spread']:+.1%}")
        summary.add_row("Mean Price", f"${epoch_metrics['mean_price']:,.2f}")
        summary.add_row("Price CV", f"{epoch_metrics['price_cv']:.4f}")
        summary.add_row("Vacancy Rate", f"{epoch_metrics['vacancy_rate']:.1%}")
        summary.add_row("HHI", f"{epoch_metrics['hhi']:.4f}")
        summary.add_row("Hub Reward", f"{hub_results['mean_eval_reward']:.4f}")
        summary.add_row("Epoch Time", f"{epoch_time:.1f}s")
        _console.print(summary)

        # Save training log (crash-safe)
        with open(save_dir / "training_log.json", "w") as f:
            json.dump(training_log, f, indent=2)

        # -------------------------------------------------------------------
        # 2d. Check convergence
        # -------------------------------------------------------------------
        if len(training_log) >= convergence_window:
            recent = training_log[-convergence_window:]

            # Check 1: Independent reward std stabilized
            reward_stds = [m["independent_reward_std"] for m in recent]
            rv = float(np.var(reward_stds))
            if rv < reward_var_threshold:
                converged = True
                converge_reason = f"reward_std variance {rv:.6f} < {reward_var_threshold}"

            # Check 2: Price CV is low
            if not converged and recent[-1]["price_cv"] < price_cv_threshold:
                converged = True
                converge_reason = f"price CV {recent[-1]['price_cv']:.6f} < {price_cv_threshold}"

        if converged:
            print(f"\n  ** CONVERGED: {converge_reason} **")
            break

    # -----------------------------------------------------------------------
    # 3. Save final models + update zoo for future runs
    # -----------------------------------------------------------------------
    ippo_model.save(str(save_dir / "ippo_model"))
    if hub_model is not None:
        hub_model.save(str(save_dir / "hub_model"))

        # Auto-populate zoo so future runs at this K/N warm-start
        final_reward = training_log[-1]["hub_mean_reward"] if training_log else 0.0
        hub_arch = "attention" if hub_policy_kwargs and "features_extractor_class" in hub_policy_kwargs else "mlp"
        save_to_zoo(
            model=hub_model, model_type="hub_partial",
            num_landlords=N, num_adopted=K,
            architecture=hub_arch,
            eval_reward=final_reward,
            training_steps=hub_steps * len(training_log),
        )
        save_to_zoo(
            model=ippo_model, model_type="ippo",
            num_landlords=N,
            eval_reward=final_reward,
            training_steps=ippo_steps * len(training_log),
        )
        print(f"  Updated zoo with hub K={K}/N={N} and IPPO N={N}")

    total_time = time.perf_counter() - total_start

    # -----------------------------------------------------------------------
    # 4. Print summary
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
        print(f"    Adopted price:     ${final['adopted_mean_price']:.2f}")
        print(f"    Independent price: ${final['independent_mean_price']:.2f}")
        print(f"    Price spread:      {final['price_spread']:.4f}")
        print(f"    Mean price:        ${final['mean_price']:.2f}")
        print(f"    Vacancy:           {final['vacancy_rate']:.4f}")
        print(f"    HHI:               {final['hhi']:.4f}")

    return {
        "hub_model": hub_model,
        "ippo_model": ippo_model,
        "training_log": training_log,
        "converged": converged,
        "converge_reason": converge_reason,
        "total_time_s": round(total_time, 2),
    }
