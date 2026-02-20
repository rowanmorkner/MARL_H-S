

## Training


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
| `--episodes`            | 500  | Number of training episodes |
| `--lr`                  | 3e-4 | Learning rate |
| `--batch-size`          | 64   | Mini-batch size for PPO updates |
| `--save-dir`            | `models/ippo_default` | Where to save the trained model |
| `--num-landlords`       | 5     | Number of landlord agents |
| `--num-tenants`         | 1000  | Number of tenants in the market |
| `--num-steps`           | 120   |  Episode length in months |
| `--seed`                | 42    | Random seed for the environment |
| `--tensorboard`         | *(disabled)* | Directory for TensorBoard economic telemetry |
| `avg-income`            | 65000 | Average yearly tenant income in dollars |
| `initial-rent`          | 1500  | Starting rent for all landlords in $/mo |
| `--marginal-cost`       | 350   | Landlord cost per unit per month in dollars |
| `--moving-cost`         | 2000  | Tenant switching cost in dollars |
| `--affordability-ratio` | 0.5   | Max rent-to-income ratio for tenants |
| `--logit-temperature`   | 1.0   | Tenant choice randomness; higher = more random |
| `--quality-baseline`    | 0.5   | Base quality for all landlords (0 to 1) |
| `--lease-term`          | 12    | Lease term in months for training (shorter = faster feedback) |
| `--excess-supply`       | 0.05  | Excess supply ratio: total units = tenants * (1 + ratio) |



## TensorBoard Monitoring

Launch TensorBoard in a **separate terminal** (same directory):

```bash
uv run tensorboard --logdir tb_logs
```

Open `http://localhost:6006` in your browser. Metrics update live during training.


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

Add `--no-analyze` to skip plot generation.

### CLI Options



| Flag | Default | Description |
|------|---------|-------------|
| `--agent-type` | `RLAgent` | Which agent class to simulate
| `--model-path` | `models/ippo_default/ippo_model.zip` | Path to the trained RL model |
| `--steps` | 120 | Number of months to simulate |
| `--tenants` | 1000 | Number of tenants in the simulation |
| `--landlords` | 5 | Number of landlords in the simulation |
| `--price` | 500 | Initial rent price for all landlords |
| `--excess-supply` | 0.0 | Initial excess supply (vacancy rate) in the market |
| `--stochastic` | *(disabled)* | Whether to enable stochastic elements in the environment (income shocks, etc.) |
| `-o`, `--output-dir` | `data/raw` | Directory to save raw simulation data and generated plots |
| `--no-analyze` | *(disabled)* | If set, skip generating plots and only save
| `seed` | 42 | Random seed for reproducibility |


