# Phase 2: Two-Level Training Loop

## Goal
Implement the alternating optimization training script that co-trains the Hub policy and landlord policies. This is the core mechanism that enables the Hub to learn effective recommendations and landlords to learn whether to follow them.

## Prerequisites
- Phase 1 complete (HubSpokeHousingMarketEnv, HubTrainingEnv, HubAgent)

---

## Tasks

### 2.1 Implement `scripts/train_two_level.py`
**File:** `scripts/train_two_level.py`
**Effort:** Large
**Dependencies:** Phase 1

The main alternating optimization script following Zheng et al. (2022).

**CLI interface:**
```
uv run python scripts/train_two_level.py \
  --outer-epochs 15 \
  --landlord-steps 100000 \
  --hub-steps 100000 \
  --lr 3e-4 \
  --hub-lr 3e-4 \
  --batch-size 2048 \
  --num-envs 4 \
  --hub-reward-variant linear \
  --save-dir models/two_level_1 \
  --tensorboard \
  [--all-shared-simulation-flags]
```

**Algorithm:**
```
1. Initialize random landlord policies (shared-parameter IPPO, same arch as Control)
2. Initialize random Hub policy (PPO with MlpPolicy, obs=Box(4*N+3), act=MultiDiscrete([5]*N))
3. For each outer epoch (0..outer_epochs-1):
   a. FREEZE Hub policy
   b. Create HubSpokeHousingMarketEnv with frozen Hub
   c. Train landlord IPPO for --landlord-steps against frozen Hub
   d. Save landlord checkpoint
   e. FREEZE landlord policies
   f. Create HubTrainingEnv with frozen landlords
   g. Train Hub PPO for --hub-steps against frozen landlords
   h. Save Hub checkpoint
   i. Log telemetry: compliance_rate, mean_prices, hub_reward, landlord_rewards
   j. Check convergence criteria
4. Save final Hub + landlord models
5. Print training summary
```

**Convergence criteria (any of):**
- Landlord reward variance < threshold over last K episodes
- Hub compliance rate stabilized (slope < threshold over last K outer epochs)
- Price coefficient of variation < threshold
- Max outer epochs reached

**Model save structure:**
```
models/two_level_1/
  hub_model.zip           # Final Hub PPO
  landlord_model.zip      # Final shared-parameter landlord PPO
  hub_epoch_{N}.zip       # Hub checkpoint per outer epoch
  landlord_epoch_{N}.zip  # Landlord checkpoint per outer epoch
  training_log.json       # Epoch-by-epoch metrics
  config.json             # Full SimulationConfig + training hyperparams
```

---

### 2.2 Implement Freeze/Thaw Utilities
**File:** `src/training.py` (modify) or new `src/training_utils.py`
**Effort:** Small
**Dependencies:** None

Helper functions for the alternating optimization:

- `freeze_policy(model)`: extract a deterministic callable from an SB3 model that doesn't update
  - Returns a function `(obs) -> action` that calls `model.predict(obs, deterministic=True)`
  - The returned callable holds a reference to the model weights (no copy needed since we're not training it)
- `create_frozen_hub_policy(hub_model, num_landlords)`: returns callable for HubSpokeHousingMarketEnv
- `create_frozen_landlord_policies(landlord_model)`: returns callable for HubTrainingEnv

**Key consideration:** When freezing for the other level's training, we need the frozen policy to be deterministic and not consume GPU memory for gradients. Use `torch.no_grad()` context in the wrapper.

---

### 2.3 Adapt IPPO Training for Hub-Spoke Env
**File:** `src/training.py` (modify)
**Effort:** Medium
**Dependencies:** Phase 1

The existing `train_ippo()` function works with `HousingMarketEnv`. We need a variant (or parameterization) that works with `HubSpokeHousingMarketEnv`:

- Accept `hub_policy` parameter to pass to the env
- Landlord observation space is now Box(6,) instead of Box(5,)
- Everything else (SuperSuit wrapping, SB3 PPO, shared policy) remains identical

Options:
1. **Parameterize `train_ippo()`** to accept an optional `hub_policy` and env class — cleanest
2. **New function `train_ippo_with_hub()`** — more explicit but duplicates code

Recommend Option 1: add `env_class` and `env_kwargs` parameters to `train_ippo()`.

---

### 2.4 Hub PPO Training Function
**File:** `src/training.py` (modify) or `src/hub_training.py`
**Effort:** Medium
**Dependencies:** #2.2, Phase 1

Single-agent PPO training for the Hub using `HubTrainingEnv`:

```python
def train_hub(
    config: SimulationConfig,
    frozen_landlord_policies,
    total_timesteps: int,
    learning_rate: float,
    save_dir: str,
    hub_model: PPO | None = None,  # continue from checkpoint
    tensorboard_log: str | None = None,
) -> dict:
    """Train Hub PPO against frozen landlord policies."""
    env = HubTrainingEnv(config, frozen_landlord_policies)
    if hub_model is None:
        hub_model = PPO("MlpPolicy", env, learning_rate=learning_rate, ...)
    else:
        hub_model.set_env(env)
    hub_model.learn(total_timesteps=total_timesteps)
    hub_model.save(save_dir / "hub_model.zip")
    return {"model_path": ..., "training_time_s": ..., "eval_reward": ...}
```

**Notes:**
- Hub uses `MultiDiscrete([5]*N)` action space — SB3 PPO supports this natively
- `net_arch: [64, 64]` to start (MlpPolicy), upgradeable to attention extractor later
- Consider `ent_coef=0.01` or higher for initial exploration of recommendation space

---

### 2.5 Training Telemetry & Logging
**File:** `src/callbacks.py` (modify)
**Effort:** Small
**Dependencies:** #2.1

Per outer epoch, log to TensorBoard and JSON:
- `outer_epoch`: epoch index
- `landlord/mean_reward`: average landlord episode reward
- `landlord/reward_std`: reward variance
- `hub/mean_reward`: average Hub episode reward
- `hub/compliance_rate`: fraction of compliances across all (landlord, step) pairs
- `market/mean_price`: average listed rent
- `market/price_cv`: coefficient of variation of prices
- `market/vacancy_rate`: market-wide vacancy
- `market/hhi`: Herfindahl-Hirschman Index

Also log per-inner-step metrics within each phase (standard SB3 logging).

---

### 2.6 Integration Test: End-to-End Training
**File:** `tests/test_two_level_training.py`
**Effort:** Medium
**Dependencies:** #2.1–#2.4

**Test cases:**
- Training runs for 1 outer epoch without error (small --landlord-steps and --hub-steps)
- Hub and landlord checkpoints are saved correctly
- Training can resume from checkpoints
- Compliance rate is logged and non-NaN
- Landlord obs space is Box(6,) during treatment training
- Hub obs space is Box(4*N+3)
- Both models improve (reward increases) over a few outer epochs (smoke test with tiny steps)

---

## Design Decisions to Confirm

1. **Shared vs independent landlord policies in treatment:** The Control uses shared-parameter IPPO (all landlords share one policy). Should Treatment also use shared-parameter? **Recommendation: Yes** — this controls for the policy architecture and isolates the Hub effect.

2. **Hub policy initialization:** Random init vs warm-start from a heuristic (e.g., always recommend Hold)? **Recommendation: Random init** — let the Hub learn from scratch, consistent with the research framing.

3. **Inner step counts:** Should landlord and Hub phases have the same number of steps? **Recommendation: Start symmetric** (100k each), then tune based on convergence speed. If one level converges much faster, make it asymmetric.

4. **Learning rate schedule:** Should LR decay across outer epochs? **Recommendation: Constant LR** to start, add cosine/linear decay if training is unstable.

---

## Acceptance Criteria
- [ ] `train_two_level.py` runs end-to-end and saves both models
- [ ] Alternating optimization produces decreasing loss / increasing reward for both levels
- [ ] Compliance rate changes over training (not stuck at 0 or 1)
- [ ] TensorBoard shows all Hub + market metrics
- [ ] Checkpointing works (can resume from any outer epoch)
- [ ] Training log JSON captures epoch-by-epoch metrics

## Estimated Effort
~3-4 days of implementation + debugging training dynamics
