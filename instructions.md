# Phase 3: RL Training & Simulation Instructions

## Prerequisites

From the project root (`capstone/`), install all dependencies:

```bash
uv sync
```

This installs `stable-baselines3`, `supersuit`, `pettingzoo`, and all other requirements.

## Step 1: Train IPPO Agents

The training script uses Independent PPO (parameter-shared across all landlord agents) via Stable Baselines3.

**Basic training run:**

```bash
uv run python marl_econ_project/scripts/train_ippo.py \
  --episodes 500 \
  --save-dir marl_econ_project/models/run1
```

**Full set of options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes` | 500 | Number of training episodes |
| `--lr` | 3e-4 | Learning rate |
| `--batch-size` | 64 | Mini-batch size for PPO updates |
| `--save-dir` | `models/ippo_default` | Where to save the trained model |
| `--num-landlords` | 5 | Number of landlord agents |
| `--num-tenants` | 1000 | Number of tenants in the market |
| `--num-steps` | 120 | Episode length in months |
| `--seed` | 42 | Random seed for the environment |

**Example — longer run with tuned hyperparameters:**

```bash
uv run python marl_econ_project/scripts/train_ippo.py \
  --episodes 1000 \
  --lr 1e-4 \
  --num-landlords 5 \
  --num-tenants 1000 \
  --save-dir marl_econ_project/models/long_run
```

Training outputs two files in the save directory:
- `ippo_model.zip` — the trained PPO model weights
- `config.txt` — training hyperparameters for reproducibility

## Step 2: Run a Simulation with the Trained Model

### Option A: Command-line (collect_data.py)

```bash
uv run python marl_econ_project/scripts/collect_data.py \
  --agent-type RLAgent \
  --model-path marl_econ_project/models/run1/ippo_model.zip \
  --steps 120 \
  --tenants 1000 \
  --landlords 5 \
  -o marl_econ_project/data/raw
```

This produces:
- `tenant_history.csv` — full tenant state at every timestep
- `market_history.csv` — per-landlord price, occupancy, and revenue
- `tenant_analysis/` — auto-generated plots and summary statistics

Add `--no-analyze` to skip plot generation.

### Option B: GUI (run_gui.py)

```bash
uv run python marl_econ_project/scripts/run_gui.py
```

1. Select **RLAgent** from the "Agent Type" dropdown
2. Enter the path to your trained model in the "Model Path" field (e.g. `marl_econ_project/models/run1/ippo_model.zip`)
3. Configure market parameters as desired
4. Click **Run Simulation**

## Step 3: Compare RL vs Baseline Agents

Run the same scenario with both agent types and compare the analysis output:

```bash
# Baseline (deterministic heuristic)
uv run python marl_econ_project/scripts/collect_data.py \
  --agent-type OccupancyRuleAgent \
  --steps 120 \
  -o marl_econ_project/data/raw/baseline

# Trained RL agents
uv run python marl_econ_project/scripts/collect_data.py \
  --agent-type RLAgent \
  --model-path marl_econ_project/models/run1/ippo_model.zip \
  --steps 120 \
  -o marl_econ_project/data/raw/rl_run
```

Each output directory will contain analysis plots (price trajectories, occupancy rates, revenue, vacancy trends, etc.) for side-by-side comparison.

## Step 4: Monitor Training with TensorBoard

The training script supports economic telemetry via TensorBoard. Pass `--tensorboard DIR` to enable it:

```bash
uv run python marl_econ_project/scripts/train_ippo.py \
  --episodes 500 \
  --save-dir marl_econ_project/models/run1 \
  --tensorboard marl_econ_project/tb_logs
```

Then launch TensorBoard to view live metrics:

```bash
tensorboard --logdir marl_econ_project/tb_logs
```

### Metrics Logged

| Metric | Description |
|--------|-------------|
| `econ/market_mean_price` | Average price across all landlords |
| `econ/price_dispersion` | Std dev of prices (convergence indicator) |
| `econ/collusion_index` | 0 = competitive (marginal cost), 1 = monopolistic (price ceiling) |
| `econ/market_vacancy_rate` | Fraction of tenants without a landlord |
| `econ/mean_occupancy` | Average occupancy fraction across landlords |
| `econ/mean_revenue` | Average landlord revenue |
| `econ/mean_reward` | Mean reward across agents per step |
| `econ/rolling_reward_100` | 100-step rolling average reward (smoothed) |
| `econ/policy_entropy` | Policy exploration indicator (higher = more random) |
| `econ/agent_N_price` | Individual landlord prices (when <= 10 landlords) |

The **collusion index** is the key thesis metric: it measures how far above marginal cost the agents are pricing. Watch for this to rise and stabilize during training — that signals learned tacit collusion.

## Important Notes

- **Landlord count must match:** The number of landlords used during simulation must match the number used during training (since agents share a single policy trained on that market size).
- **Model path:** Always point to the `.zip` file produced by training.
- **RandomAgent** is also available as a third baseline (`--agent-type RandomAgent`) for comparison against both the heuristic and RL agents.
