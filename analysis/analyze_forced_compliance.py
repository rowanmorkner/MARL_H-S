"""
Analysis of sim_10ll_20260309_000258: Forced Compliance Experiment

10 landlords, 5 eval episodes, 120 timesteps.
- Control: independent IPPO landlords (no hub)
- Treatment: landlords forced to comply with hub recommendations (complied=1.0)

Saves plots to graphs/forced_compliance/
"""

import duckdb
import matplotlib.pyplot as plt
from pathlib import Path

EXP = "sim_10ll_20260309_000258"
OUT = Path(__file__).parent.parent / "graphs" / "forced_compliance"
OUT.mkdir(parents=True, exist_ok=True)

DB = Path(__file__).parent.parent / "results" / "all_experiments.duckdb"
conn = duckdb.connect(str(DB), read_only=True)


# ── 1. Price trajectories: control vs treatment ──────────────────────────────

df = conn.sql(f"""
    SELECT timestep, condition, AVG(price) as mean_price,
           STDDEV(price) as std_price
    FROM experiment_panel
    WHERE experiment_id = '{EXP}'
    GROUP BY timestep, condition
    ORDER BY timestep
""").fetchdf()

fig, ax = plt.subplots(figsize=(10, 5))
for cond, group in df.groupby('condition'):
    color = '#E69F00' if cond == 'treatment' else '#56B4E9'
    ax.plot(group['timestep'], group['mean_price'], label=cond, color=color, linewidth=2)
    ax.fill_between(group['timestep'],
                    group['mean_price'] - group['std_price'],
                    group['mean_price'] + group['std_price'],
                    alpha=0.15, color=color)

ax.set_xlabel('Timestep (month)')
ax.set_ylabel('Mean Price ($)')
ax.set_title('Price Trajectories: Control vs Forced Compliance')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / '1_price_trajectories.png', dpi=150, bbox_inches='tight')
plt.close()
print("1. Price trajectories saved")


# ── 2. Per-landlord price evolution ──────────────────────────────────────────

df_ll = conn.sql(f"""
    SELECT timestep, landlord_id, condition, AVG(price) as mean_price
    FROM experiment_panel
    WHERE experiment_id = '{EXP}'
    GROUP BY timestep, landlord_id, condition
    ORDER BY timestep
""").fetchdf()

# Landlords 0-4 = hub-controlled (forced compliance), 5-9 = independent
ADOPTED = {0, 1, 2, 3, 4}

fig, ax = plt.subplots(figsize=(12, 6))

# Control (no-hub baseline)
ctrl = df_ll[df_ll.condition == 'control']
for i, ll_id in enumerate(sorted(ctrl.landlord_id.unique())):
    ll_data = ctrl[ctrl.landlord_id == ll_id]
    ax.plot(ll_data.timestep, ll_data.mean_price, alpha=0.4, linewidth=1,
            color='#999999', label='Control' if i == 0 else '_nolegend_')

# Treatment: forced compliance (0-4)
treat = df_ll[df_ll.condition == 'treatment']
for i, ll_id in enumerate(sorted(ADOPTED)):
    ll_data = treat[treat.landlord_id == ll_id]
    ax.plot(ll_data.timestep, ll_data.mean_price, alpha=0.7, linewidth=1.5,
            color='#E69F00', label='Forced Compliance' if i == 0 else '_nolegend_')

# Treatment: independent (5-9)
indep_ids = sorted(set(treat.landlord_id.unique()) - ADOPTED)
for i, ll_id in enumerate(indep_ids):
    ll_data = treat[treat.landlord_id == ll_id]
    ax.plot(ll_data.timestep, ll_data.mean_price, alpha=0.7, linewidth=1.5,
            color='#56B4E9', label='Independent' if i == 0 else '_nolegend_')

ax.set_xlabel('Timestep (month)')
ax.set_ylabel('Price ($)')
ax.set_title('Per-Landlord Price Trajectories (Treatment Market)')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / '2_per_landlord_prices.png', dpi=150, bbox_inches='tight')
plt.close()
print("2. Per-landlord prices saved")


# ── 3. Hub recommended price vs actual price ─────────────────────────────────

df_hub = conn.sql(f"""
    SELECT timestep,
           AVG(price) as actual_price,
           AVG(hub_recommended_price) as rec_price
    FROM experiment_panel
    WHERE experiment_id = '{EXP}' AND condition = 'treatment'
    GROUP BY timestep
    ORDER BY timestep
""").fetchdf()

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df_hub.timestep, df_hub.actual_price, color='#E69F00', linewidth=2,
        label='Actual Price (treatment)')
ax.plot(df_hub.timestep, df_hub.rec_price, color='#CC79A7', linewidth=2,
        linestyle='--', label='Hub Recommended Price')

# Also plot control for reference
ctrl = df[df.condition == 'control']
ax.plot(ctrl.timestep, ctrl.mean_price, color='#56B4E9', linewidth=2,
        label='Control Price')

ax.set_xlabel('Timestep (month)')
ax.set_ylabel('Price ($)')
ax.set_title('Hub Recommendations vs Actual vs Control')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / '3_hub_vs_actual_price.png', dpi=150, bbox_inches='tight')
plt.close()
print("3. Hub recommended vs actual saved")


# ── 4. Occupancy and vacancy comparison ──────────────────────────────────────

df_occ = conn.sql(f"""
    SELECT timestep, condition,
           AVG(occupancy) as mean_occ,
           AVG(vacancy_rate) as mean_vacancy
    FROM experiment_panel
    WHERE experiment_id = '{EXP}'
    GROUP BY timestep, condition
    ORDER BY timestep
""").fetchdf()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for cond, group in df_occ.groupby('condition'):
    color = '#E69F00' if cond == 'treatment' else '#56B4E9'
    ax1.plot(group.timestep, group.mean_occ, label=cond, color=color, linewidth=2)
    ax2.plot(group.timestep, group.mean_vacancy, label=cond, color=color, linewidth=2)

ax1.set_xlabel('Timestep')
ax1.set_ylabel('Mean Occupancy')
ax1.set_title('Occupancy Rate')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.set_xlabel('Timestep')
ax2.set_ylabel('Vacancy Rate')
ax2.set_title('Market Vacancy Rate')
ax2.legend()
ax2.grid(True, alpha=0.3)

fig.suptitle('Occupancy & Vacancy: Control vs Forced Compliance', fontsize=14)
plt.tight_layout()
plt.savefig(OUT / '4_occupancy_vacancy.png', dpi=150, bbox_inches='tight')
plt.close()
print("4. Occupancy & vacancy saved")


# ── 5. Profit comparison ────────────────────────────────────────────────────

df_profit = conn.sql(f"""
    SELECT timestep, condition,
           AVG(profit) as mean_profit,
           AVG(revenue) as mean_revenue
    FROM experiment_panel
    WHERE experiment_id = '{EXP}'
    GROUP BY timestep, condition
    ORDER BY timestep
""").fetchdf()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for cond, group in df_profit.groupby('condition'):
    color = '#E69F00' if cond == 'treatment' else '#56B4E9'
    ax1.plot(group.timestep, group.mean_profit, label=cond, color=color, linewidth=2)
    ax2.plot(group.timestep, group.mean_revenue, label=cond, color=color, linewidth=2)

ax1.set_xlabel('Timestep')
ax1.set_ylabel('Mean Profit ($)')
ax1.set_title('Per-Landlord Profit')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.set_xlabel('Timestep')
ax2.set_ylabel('Mean Revenue ($)')
ax2.set_title('Per-Landlord Revenue')
ax2.legend()
ax2.grid(True, alpha=0.3)

fig.suptitle('Profit & Revenue: Control vs Forced Compliance', fontsize=14)
plt.tight_layout()
plt.savefig(OUT / '5_profit_revenue.png', dpi=150, bbox_inches='tight')
plt.close()
print("5. Profit & revenue saved")


# ── 6. Hub reward over time ─────────────────────────────────────────────────

df_hub_r = conn.sql(f"""
    SELECT timestep, AVG(hub_reward) as mean_hub_reward
    FROM experiment_panel
    WHERE experiment_id = '{EXP}' AND condition = 'treatment'
    GROUP BY timestep
    ORDER BY timestep
""").fetchdf()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df_hub_r.timestep, df_hub_r.mean_hub_reward, color='#009E73', linewidth=2)
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.4)
ax.set_xlabel('Timestep (month)')
ax.set_ylabel('Hub Reward')
ax.set_title('Hub Reward Over Time (Treatment)')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / '6_hub_reward.png', dpi=150, bbox_inches='tight')
plt.close()
print("6. Hub reward saved")


# ── 7. Per-episode variation ─────────────────────────────────────────────────

df_ep = conn.sql(f"""
    SELECT episode_id, timestep, condition,
           AVG(price) as mean_price
    FROM experiment_panel
    WHERE experiment_id = '{EXP}'
    GROUP BY episode_id, timestep, condition
    ORDER BY episode_id, timestep
""").fetchdf()

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, cond in zip(axes, ['control', 'treatment']):
    sub = df_ep[df_ep.condition == cond]
    for ep in sorted(sub.episode_id.unique()):
        ep_data = sub[sub.episode_id == ep]
        ax.plot(ep_data.timestep, ep_data.mean_price, alpha=0.5, linewidth=1.5,
                label=f'Ep {ep}')
    ax.set_xlabel('Timestep (month)')
    ax.set_title(f'{cond.title()}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel('Mean Price ($)')
fig.suptitle('Price Trajectories by Episode', fontsize=14)
plt.tight_layout()
plt.savefig(OUT / '7_per_episode.png', dpi=150, bbox_inches='tight')
plt.close()
print("7. Per-episode saved")


# ── 8. Summary statistics table ──────────────────────────────────────────────

summary = conn.sql(f"""
    SELECT condition,
           ROUND(AVG(price), 0) as avg_price,
           ROUND(STDDEV(price), 0) as std_price,
           ROUND(AVG(occupancy), 3) as avg_occupancy,
           ROUND(AVG(vacancy_rate), 3) as avg_vacancy,
           ROUND(AVG(profit), 0) as avg_profit,
           ROUND(AVG(revenue), 0) as avg_revenue,
           ROUND(AVG(moves), 1) as avg_moves
    FROM experiment_panel
    WHERE experiment_id = '{EXP}'
    GROUP BY condition
""").fetchdf()

# Second-half stats (converged)
summary_conv = conn.sql(f"""
    SELECT condition,
           ROUND(AVG(price), 0) as avg_price,
           ROUND(STDDEV(price), 0) as std_price,
           ROUND(AVG(occupancy), 3) as avg_occupancy,
           ROUND(AVG(vacancy_rate), 3) as avg_vacancy,
           ROUND(AVG(profit), 0) as avg_profit
    FROM experiment_panel
    WHERE experiment_id = '{EXP}' AND timestep >= 60
    GROUP BY condition
""").fetchdf()

print("\n" + "="*60)
print(f"SUMMARY: {EXP}")
print("10 landlords | 5 episodes | 120 timesteps | Forced compliance")
print("="*60)
print("\nFull trajectory:")
print(summary.to_string(index=False))
print("\nConverged (timestep >= 60):")
print(summary_conv.to_string(index=False))

# Treatment premium
premium = conn.sql(f"""
    SELECT ROUND(AVG(t.price - c.price), 0) as price_diff,
           ROUND(AVG((t.price - c.price) / c.price) * 100, 1) as pct_premium,
           ROUND(AVG(t.profit - c.profit), 0) as profit_diff,
           ROUND(AVG(t.occupancy - c.occupancy), 3) as occ_diff,
           ROUND(AVG(t.hub_recommended_price), 0) as avg_hub_rec
    FROM experiment_panel c
    JOIN experiment_panel t
      ON c.experiment_id = t.experiment_id
      AND c.episode_id = t.episode_id
      AND c.timestep = t.timestep
      AND c.landlord_id = t.landlord_id
    WHERE c.condition = 'control' AND t.condition = 'treatment'
      AND c.experiment_id = '{EXP}'
      AND c.timestep >= 60
""").fetchdf()
print("\nTreatment premium (converged):")
print(premium.to_string(index=False))

conn.close()
print(f"\nAll plots saved to {OUT}/")
