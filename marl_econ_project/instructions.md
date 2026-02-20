# MARL Housing Market — Setup & Usage

## Quick Start

```bash
# 1. Install uv if you don't have it (https://docs.astral.sh/uv/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Navigate into the project
cd marl_econ_project

# 3. Create venv and install all dependencies
uv sync

# 4. Train agents with live TensorBoard monitoring
uv run python scripts/train_ippo.py --episodes 500 --save-dir models/run1 --tensorboard tb_logs

# 5. View training metrics (in a second terminal, from the same directory)
uv run tensorboard --logdir tb_logs
# Then open http://localhost:6006
```

`uv sync` reads `pyproject.toml`, creates a local `.venv/`, and installs everything
(PyTorch, SB3, PettingZoo, TensorBoard, etc.). Python 3.11 is pinned via `.python-version`.

**All commands below assume you are inside `marl_econ_project/`.**

---

## Training

### Basic Run

```bash
uv run python scripts/train_ippo.py \
  --episodes 500 \
  --save-dir models/run1
```

### With TensorBoard Telemetry

```bash
uv run python scripts/train_ippo.py \
  --episodes 500 \
  --save-dir models/run1 \
  --tensorboard tb_logs
```

### Long Run (tuned hyperparameters)

```bash
uv run python scripts/train_ippo.py \
  --episodes 100 \
  --lr 1e-4 \
  --num-landlords 10 \
  --num-tenants 1000 \
  --save-dir models/ippo_6 \
  --initial-rent 500 
```

### CLI Options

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
| `--tensorboard` | *(disabled)* | Directory for TensorBoard economic telemetry |

### Training Output

The save directory will contain:
- `ippo_model.zip` — trained PPO model weights
- `config.txt` — all hyperparameters for reproducibility

---

## TensorBoard Monitoring

Launch TensorBoard in a **separate terminal** (same directory):

```bash
uv run tensorboard --logdir tb_logs
```

Open `http://localhost:6006` in your browser. Metrics update live during training.

### Economic Metrics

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

The **collusion index** is the key thesis metric: how far above marginal cost the
agents are pricing. Watch for it to rise and stabilize — that signals learned tacit collusion.

---

## Running Simulations

### Command-Line

```bash
uv run python scripts/collect_data.py \
  --agent-type RLAgent \
  --model-path models/ippo_6/ippo_model.zip \
  --steps 120 \
  --tenants 1000 \
  --landlords 10 \
  --price 500 \
  --excess-supply 0.05 \
  --stochastic \
  -o data/raw
```

Output:
- `tenant_history.csv` — full tenant state at every timestep
- `market_history.csv` — per-landlord price, occupancy, and revenue
- `*_analysis/` — auto-generated plots and summary statistics

Add `--no-analyze` to skip plot generation.

### GUI

```bash
uv run python scripts/run_gui.py
```

1. Select **RLAgent** from the "Agent Type" dropdown
2. Enter the model path (e.g. `models/run1/ippo_model.zip`)
3. Configure parameters and click **Run Simulation**

---

## Comparing Agents

Run the same scenario with different agent types:

```bash
# Baseline (deterministic heuristic)
uv run python scripts/collect_data.py \
  --agent-type OccupancyRuleAgent \
  --steps 120 \
  -o data/raw/baseline

# Trained RL agents
uv run python scripts/collect_data.py \
  --agent-type RLAgent \
  --model-path models/run1/ippo_model.zip \
  --steps 120 \
  -o data/raw/rl_run
```
uv run python scripts/collect_data.py \
  --agent-type RLAgent \
  --model-path models/long_run/ippo_model.zip \
  --steps 120 \
  -o data/raw/ippo_1000_run

Each output directory contains analysis plots for side-by-side comparison.

---

## Other Scripts

| Script | Purpose |
|--------|---------|
| `scripts/sanity_check.py` | Validate physics engine with dumb agents |
| `scripts/benchmark.py` | Benchmark physics engine step throughput |
| `scripts/analyze.py` | Generate plots from existing CSV files |
| `scripts/sweep_modal.py` | Cloud grid-search via Modal (requires `uv sync --extra modal`) |
| `scripts/download_results.py` | Download sweep results from Modal Volume |

---

## Notes

- **Landlord count must match** between training and simulation (shared policy is trained for a specific market size).
- **Model path** should always point to the `.zip` file produced by training.
- **RandomAgent** is available as a third baseline (`--agent-type RandomAgent`).
- **Tests:** `uv sync --extra dev && uv run pytest tests/ -v`
