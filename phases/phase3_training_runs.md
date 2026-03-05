# Phase 3: Training Runs (Control + Treatment)

## Goal
Train both the Control (IPPO-only) and Treatment (Hub + landlords) agents to convergence. These trained policies are the inputs to the evaluation phase.

## Prerequisites
- Phase 1 complete (infrastructure)
- Phase 2 complete (training scripts)
- Compute resources available (local GPU or Modal)

---

## Tasks

### 3.1 Train Control Group (IPPO)
**Script:** `scripts/train_ippo.py` (existing)
**Effort:** Compute-bound (~2-8 hours depending on hardware)

Run the existing IPPO training pipeline to convergence:

```bash
uv run python scripts/train_ippo.py \
  --episodes 500 \
  --lr 3e-4 \
  --batch-size 2048 \
  --num-envs 8 \
  --tensorboard \
  --num-tenants 1000 \
  --num-landlords 5 \
  --num-steps 120
```

**Convergence indicators (monitor via TensorBoard):**
- Episode reward stabilizes (variance < 5% of mean over last 50 episodes)
- Prices converge (CV < 0.05)
- Occupancy rates stabilize near target
- HHI stabilizes

**Output:** `models/control_final/ippo_model.zip`

**Notes:**
- May need multiple runs with different seeds to find good hyperparams
- Use existing `sweep_episodes.py` or `sweep_modal.py` if needed
- Document the final hyperparameters used

---

### 3.2 Train Treatment Group (Two-Level)
**Script:** `scripts/train_two_level.py` (Phase 2)
**Effort:** Compute-bound (~4-16 hours, 2x Control due to alternating)

```bash
uv run python scripts/train_two_level.py \
  --outer-epochs 15 \
  --landlord-steps 100000 \
  --hub-steps 100000 \
  --lr 3e-4 \
  --hub-lr 3e-4 \
  --batch-size 2048 \
  --num-envs 4 \
  --tensorboard \
  --num-tenants 1000 \
  --num-landlords 5 \
  --num-steps 120
```

**Convergence indicators:**
- Hub compliance rate stabilizes (not trending up/down over last 3 outer epochs)
- Landlord rewards stabilize within each phase
- Hub reward stabilizes within each phase
- Prices stabilize across outer epochs

**Output:**
- `models/treatment_final/hub_model.zip`
- `models/treatment_final/landlord_model.zip`

---

### 3.3 Hyperparameter Tuning (if needed)
**Effort:** Variable

If initial training runs don't converge or produce degenerate behavior:

**Common failure modes and fixes:**
| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Compliance stuck at 0 | Hub recommending bad actions | Increase Hub entropy bonus, more Hub training steps |
| Compliance stuck at 1 | Landlords not learning to deviate | Increase landlord training steps, check landlord reward |
| Prices collapse to floor | Excessive competition | Reduce logit temperature, increase switching costs |
| Prices hit ceiling | Hub too aggressive | Check Hub reward normalization, add reward clipping |
| Oscillating prices | Alternating phases too short | Increase inner step counts |
| Hub reward = 0 always | No landlord compliance | Warm-start Hub with "recommend Hold" policy |

**Sweep parameters if needed:**
- `--outer-epochs`: 10, 15, 20
- `--landlord-steps`: 50k, 100k, 200k
- `--hub-steps`: 50k, 100k, 200k
- `--lr` / `--hub-lr`: 1e-4, 3e-4, 1e-3
- `--hub-reward-variant`: linear, power_law, compliance_bonus
- `ent_coef`: 0.0, 0.01, 0.05 (for Hub)

---

### 3.4 Training Validation
**Effort:** Small

After training, validate both models produce reasonable behavior:

1. **Sanity check Control:** Run existing `sanity_check.py` with the trained Control model
2. **Sanity check Treatment:** Extend `sanity_check.py` (or write a new script) to:
   - Run HubSpokeHousingMarketEnv with both trained models
   - Verify vacancy rate is in plausible range (5-10%)
   - Verify prices are in plausible range (not at floor/ceiling)
   - Verify compliance rate is between 0.2 and 0.9 (not degenerate)
   - Verify tenant moves are occurring (market is dynamic)

3. **Compare Control vs Treatment quick-look:**
   - Run 5 episodes of each, compare mean prices
   - If Treatment prices ≈ Control prices, the Hub mechanism may not be working
   - If Treatment prices >> Control prices AND compliance is high → promising

---

### 3.5 Document Training Results
**Effort:** Small

Create a training summary document:
- Final hyperparameters for both Control and Treatment
- Training curves (screenshot TensorBoard or export)
- Convergence epoch / timestep for each
- Quick-look comparison (mean price, compliance rate, vacancy)
- Any issues encountered and how they were resolved

---

## Acceptance Criteria
- [ ] Control IPPO agent trained to convergence, produces stable prices and occupancy
- [ ] Treatment Hub + landlord agents trained to convergence
- [ ] Compliance rate is non-trivial (neither 0% nor 100%)
- [ ] Both models pass sanity checks (plausible market dynamics)
- [ ] Models saved and documented
- [ ] Training reproducible (seeds documented, configs saved)

## Estimated Effort
~2-3 days (mostly compute time + monitoring + potential re-runs)

## Compute Notes
- IPPO training: ~500 episodes × 120 steps × 5 landlords = 300k agent-steps
- Two-level training: ~15 outer epochs × 200k inner steps = 3M total steps
- Memory: ~2GB for 1000 tenants, ~8GB for 10k tenants
- Consider Modal for parallel hyperparameter sweeps
