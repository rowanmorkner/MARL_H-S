## Training

### Control Group (IPPO — independent landlords, no Hub)

#### Quick (all defaults)

```bash
uv run python scripts/train_ippo.py
```

#### Full (all flags, modify and paste)

```bash
uv run python scripts/train_ippo.py \
  --episodes 1000 \
  --lr 3e-4 \
  --batch-size 64 \
  --tensorboard tb_logs \
  --num-landlords 5 \
  --num-tenants 6942 \
  --num-steps 1200 \
  --seed 42 \
  --avg-income 92000 \
  --initial-rent 720 \
  --marginal-cost 360 \
  --moving-cost 2000 \
  --affordability-ratio 0.35 \
  --logit-temperature 2.0 \
  --lease-term 12 \
  --excess-supply 0.10 \
  --price-sensitivity 0.05 \
  --outside-option-quality -2.0 \
  --outside-option-cost 800 \
  --incumbency-bonus 0.3 \
  --soft-affordability-threshold 0.30 \
  --burden-steepness 50.0 \
  --brand-pref-weight 0.5 \
  --num-envs 8
```

#### CLI Options (Control)

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes`            | 500  | Number of training episodes |
| `--lr`                  | 3e-4 | Learning rate |
| `--batch-size`          | 64   | Mini-batch size for PPO updates |
| `--save-dir`            | `models/ippo_N` *(auto-incremented)* | Where to save the trained model |
| `--tensorboard`         | *(disabled)* | Directory for TensorBoard economic telemetry |

---

### Treatment Group (Two-Level — Hub + landlords, alternating optimization)

Trains the Hub and landlord policies via alternating optimization: freeze Hub → train landlords (IPPO) → freeze landlords → train Hub (PPO) → evaluate → check convergence. Repeats for `--outer-epochs` or until convergence.

#### Quick (all defaults)

```bash
uv run python scripts/train_two_level.py
```

#### With warm-start (recommended)

Pre-train landlords competitively, then introduce the Hub. The `--warm-start` flag
transfers control model weights to the treatment model, zero-initializing the hub
recommendation input so landlords initially ignore it and gradually learn to use it.

```bash
# Step 1: Train control landlords first
uv run python scripts/train_ippo.py --num-landlords 5 --save-dir models/control_5

# Step 2: Warm-start treatment from control weights
uv run python scripts/train_two_level.py \
  --warm-start models/control_5/ippo_model.zip \
  --num-landlords 5 \
  --num-envs 4
```

#### Full (all flags, modify and paste)

```bash
uv run python scripts/train_two_level.py \
  --outer-epochs 15 \
  --landlord-steps 100000 \
  --hub-steps 100000 \
  --lr 3e-4 \
  --hub-lr 3e-4 \
  --batch-size 2048 \
  --num-envs 4 \
  --warm-start models/control_5/ippo_model.zip \
  --save-dir models/two_level_1 \
  --tensorboard tb_logs \
  --convergence-window 5 \
  --reward-var-threshold 0.01 \
  --compliance-slope-threshold 0.005 \
  --price-cv-threshold 0.02 \
  --num-landlords 5 \
  --num-tenants 1000 \
  --num-steps 120 \
  --seed 42 \
  --hub-reward-variant linear
```

#### CLI Options (Treatment)

##### Two-Level Training

| Flag | Default | Description |
|------|---------|-------------|
| `--outer-epochs`        | 15     | Number of outer alternating epochs |
| `--landlord-steps`      | 100000 | Timesteps per landlord IPPO training phase |
| `--hub-steps`           | 100000 | Timesteps per Hub PPO training phase |
| `--lr`                  | 3e-4   | Landlord IPPO learning rate |
| `--hub-lr`              | 3e-4   | Hub PPO learning rate |
| `--batch-size`          | 2048   | Mini-batch size for PPO updates (clamped to buffer size) |
| `--num-envs`            | 4      | Parallel env copies for both landlord and Hub rollouts |
| `--warm-start`          | *(disabled)* | Path to pre-trained control IPPO model (.zip) for weight transfer |
| `--save-dir`            | `models/two_level_N` *(auto-incremented)* | Where to save models + logs |
| `--tensorboard`         | *(disabled)* | Directory for TensorBoard logging |

##### Convergence Criteria

Training stops early if any criterion is met within the sliding window:

| Flag | Default | Description |
|------|---------|-------------|
| `--convergence-window`          | 5     | Number of outer epochs in the sliding window |
| `--reward-var-threshold`        | 0.01  | Landlord reward variance threshold |
| `--compliance-slope-threshold`  | 0.005 | Compliance rate slope threshold |
| `--price-cv-threshold`          | 0.02  | Cross-landlord price CV threshold |

##### Hub Simulation Parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--hub-reward-variant`          | `linear` | Hub reward function: `linear`, `power_law`, `compliance_bonus`, or `profit_delta` |

#### Output Structure

```
models/two_level_N/
  hub_model.zip            # Final Hub PPO model
  landlord_model.zip       # Final landlord IPPO model
  config.json              # Full config for reproducibility
  training_log.json        # Per-epoch metrics (rewards, compliance, prices, HHI)
  checkpoints/
    hub_epoch_0.zip        # Per-epoch Hub checkpoints
    landlord_epoch_0.zip   # Per-epoch landlord checkpoints
    ...
```

---

#### Shared Simulation Parameters

These flags are available to `train_ippo.py`, `train_two_level.py`, and `collect_data.py`.

| Flag | Default | Description |
|------|---------|-------------|
| `--num-landlords`       | 5     | Number of landlord agents |
| `--num-tenants`         | 1000  | Number of tenants in the market |
| `--num-steps`           | 120   | Episode length in months |
| `--seed`                | 42    | Random seed for the environment |
| `--avg-income`          | 65000 | Average yearly tenant income in dollars |
| `--initial-rent`        | 1000  | Starting rent for all landlords in $/mo |
| `--marginal-cost`       | 350   | Landlord cost per unit per month in dollars |
| `--moving-cost`         | 1500  | Tenant switching cost in dollars |
| `--affordability-ratio` | 0.50  | Hard ceiling on rent-to-income ratio (monthly) |
| `--logit-temperature`   | 1.0   | Tenant choice randomness; higher = more random |
| `--quality-baseline`    | 5.0   | Base quality of stable housing vs homelessness |
| `--lease-term`          | 12    | Lease term in months |
| `--excess-supply`       | 0.05  | Excess supply ratio: total units = tenants × (1 + ratio) |

#### Tenant Decision Model (McFadden Logit)

These parameters control the theory-grounded tenant choice model. See the
[PR description](https://github.com/rowanmorkner/MARL_H-S/pull/1) for
economic references.

| Flag | Default | Description |
|------|---------|-------------|
| `--price-sensitivity`            | 0.05  | β coefficient scaling price/income into utility space |
| `--outside-option-quality`       | -2.0  | Non-financial utility of exiting the market (negative = bad) |
| `--outside-option-cost`          | 800   | Monthly dollar cost of the outside option (shelter, etc.) |
| `--incumbency-bonus`             | 0.3   | Extra utility for renewing at current landlord (status quo bias) |
| `--soft-affordability-threshold` | 0.30  | Rent-to-income ratio where quadratic penalty kicks in |
| `--burden-steepness`             | 50.0  | Quadratic penalty coefficient above soft threshold |
| `--brand-pref-weight`            | 0.5   | Weight on tenant brand_pref × landlord_quality interaction |


### Landlord Count Sweep

Trains both Control and Treatment at multiple landlord counts. Treatment training automatically warm-starts from the control model when available (control trains first by default). Optionally runs paired evaluation after each N with `--collect`.

#### Quick (train + evaluate)

```bash
uv run python scripts/sweep_landlords.py --landlords 2 5 10 15 20 --collect
```

#### Diagnostic (reduced training, fast evaluation)

```bash
uv run python scripts/sweep_landlords.py \
  --landlords 2 5 10 15 20 \
  --outer-epochs 5 \
  --landlord-steps 25000 \
  --hub-steps 25000 \
  --collect \
  --eval-episodes 5 \
  --eval-steps 60
```

#### CLI Options (Sweep)

| Flag | Default | Description |
|------|---------|-------------|
| `--landlords`      | 2 5 10 20 | Landlord counts to sweep |
| `--only`           | *(both)* | Run only `control` or `treatment` |
| `--dry-run`        | *(disabled)* | Print commands without executing |
| `--collect`        | *(disabled)* | Run paired evaluation after each N |
| `--eval-episodes`  | 5 | Evaluation episodes when `--collect` is used |
| `--eval-steps`     | 60 | Evaluation episode length (months) when `--collect` is used |
| `--episodes`       | 500 | Control group training episodes |
| `--outer-epochs`   | 15 | Treatment group outer epochs |
| `--landlord-steps` | 100000 | Treatment landlord steps per epoch |
| `--hub-steps`      | 100000 | Treatment hub steps per epoch |
| `--num-envs`       | 4 | Parallel env copies |

---

### Diagnostic Evaluation

Runs paired Control vs Treatment episodes with matched seeds, writing per-landlord-month panel data to DuckDB. Then generates a diagnostic report with Go/No-Go signals.

#### Step 1: Run Paired Evaluation

```bash
uv run python scripts/run_experiment.py \
  --control-model models/sweep_ll_5_control/ippo_model.zip \
  --treatment-dir models/sweep_ll_5_treatment/ \
  --episodes 5 \
  --num-steps 60 \
  --num-landlords 5
```

#### Step 2: Generate Diagnostic Report

```bash
uv run python scripts/diagnostic_report.py
uv run python scripts/diagnostic_report.py --experiment-id diag_ll_5
```

#### CLI Options (run_experiment.py)

| Flag | Default | Description |
|------|---------|-------------|
| `--control-model`  | *(required)* | Path to Control (IPPO) model `.zip` file |
| `--treatment-dir`  | *(required)* | Directory with `hub_model.zip` and `landlord_model.zip` |
| `--episodes`       | 5 | Number of matched-seed episodes |
| `--num-steps`      | 60 | Episode length in months |
| `--experiment-id`  | `diag_ll_{N}` | Label for this experiment in the DB |
| `--db-path`        | `data/marl.duckdb` | DuckDB file path |
| `--base-seed`      | 1000 | Seeds are `base_seed + episode_id` |

All [shared simulation parameters](#shared-simulation-parameters) are also available.

#### CLI Options (diagnostic_report.py)

| Flag | Default | Description |
|------|---------|-------------|
| `--experiment-id`  | *(all)* | Filter to a specific experiment |
| `--db-path`        | `data/marl.duckdb` | DuckDB file path |
| `--marginal-cost`  | 350 | Marginal cost for Lerner Index calculation |

#### Diagnostic Signals

The report checks three Go/No-Go criteria per landlord count:

| Signal | Threshold | Meaning |
|--------|-----------|---------|
| Compliance rate | > 0.3 and increasing | Landlords are learning to follow Hub recommendations |
| Action entropy | > 1.0 | Hub is using diverse recommendations (not collapsed) |
| Price premium | > 0 | Treatment prices exceed Control (Hub is coordinating) |

---

## TensorBoard Monitoring

Launch TensorBoard in a **separate terminal** (same directory):

```bash
uv run tensorboard --logdir tb_logs
```

Open `http://localhost:6006` in your browser. Metrics update live during training.


## Running Simulations

All simulation data is stored in `data/marl.duckdb`. Plots and `summary_stats.txt`
are still saved to `data/<model>/run_N/` for quick reference. No intermediate CSVs.

### Quick (all defaults, rule-based agent)

```bash
uv run python scripts/collect_data.py
```

### Full (all flags, modify and paste)

```bash
uv run python scripts/collect_data.py \
  --model ippo_1 \
  --stochastic \
  --no-analyze \
  --num-landlords 5 \
  --num-tenants 1000 \
  --num-steps 120 \
  --seed 42 \
  --avg-income 65000 \
  --initial-rent 1000 \
  --marginal-cost 350 \
  --moving-cost 1500 \
  --affordability-ratio 0.50 \
  --logit-temperature 1.0 \
  --quality-baseline 5.0 \
  --lease-term 12 \
  --excess-supply 0.05 \
  --price-sensitivity 0.05 \
  --outside-option-quality -2.0 \
  --outside-option-cost 800 \
  --incumbency-bonus 0.3 \
  --soft-affordability-threshold 0.30 \
  --burden-steepness 50.0 \
  --brand-pref-weight 0.5
```

uv run python scripts/collect_data.py \
  --num-landlords 5 \
  --num-tenants 1000 \
  --num-steps 120 \
  --seed 42 \
  --avg-income 65000 \
  --initial-rent 2000 

### `--model` Shorthand

| Value | Agent | Run name | Model path |
|-------|-------|----------|------------|
| `occ` *(default)* | OccupancyRuleAgent | `occ` | — |
| `random` | RandomAgent | `random` | — |
| `ippo_N` | RLAgent | `ippo_N` | `models/ippo_N/ippo_model.zip` |
| `/path/to/model.zip` | RLAgent | *(parent dir name)* | as given |


### CLI Options

#### Simulation-Specific

| Flag | Default | Description |
|------|---------|-------------|
| `--model`       | `occ` | Model shorthand: `occ`, `random`, `ippo_N`, or path to `.zip` |
| `--stochastic`  | *(disabled)* | Enable stochastic (sampling) inference for RLAgent |
| `--no-analyze`  | *(disabled)* | Skip generating plots; only insert data into DB |

All [shared simulation parameters](#shared-simulation-parameters) are also
available (landlords, tenants, steps, income, rent, logit params, etc.).


## DuckDB Data Layer

All simulation results live in `data/marl.duckdb`. The database has 5 tables:

| Table | Granularity | Description |
|-------|-------------|-------------|
| `runs` | One row per simulation run | All config params, agent type, timestamps |
| `market_history` | Per-landlord per-timestep | Prices, occupancy, revenue, moves |
| `tenant_history` | Per-tenant per-timestep | Income, rent, landlord assignment, lease state |
| `summary_stats` | One row per run | HHI, markup, homeless rate, convergence step |
| `experiment_panel` | Per-landlord per-timestep per-condition | Paired Control vs Treatment evaluation data |

### Querying

```bash
# Quick row count
python -c "import duckdb; c=duckdb.connect('data/marl.duckdb'); print(c.sql('SELECT count(*) FROM runs').fetchone())"

# Cross-sweep analysis
python -c "
import duckdb
c = duckdb.connect('data/marl.duckdb')
print(c.sql('''
    SELECT num_landlords, initial_rent, avg(hhi) as avg_hhi
    FROM runs JOIN summary_stats USING(run_id)
    GROUP BY 1, 2
    ORDER BY 1, 2
''').df())
"
```

### Migrating Existing CSV Data

If you have existing CSV data from before the DuckDB migration:

```bash
uv run python scripts/ingest_data.py
```

This walks all `data/<sweep_name>/run_N/` directories, parses sweep params from
directory names, and loads CSVs into DuckDB. Idempotent (skips runs already in DB).
