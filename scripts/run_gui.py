#!/usr/bin/env python3
"""
GUI for running housing market simulations with configurable parameters.

Launches a tkinter form where the user can set all simulation parameters,
click 'Run Simulation', and save CSV output to data/raw/.

Usage:
    python scripts/run_gui.py
"""

import csv
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from typing import List

import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import SimulationConfig
from src.physics.engine import PhysicsEngine
from src.physics.constants import (
    INCOME, CURRENT_RENT, LANDLORD_ID, LEASE_TIMER, BRAND_PREF, COMMUTE_COST
)
from src.agents import OccupancyRuleAgent, RandomAgent, RLAgent, BaseAgent
from src.analysis.report import generate_report


# Output directory for simulation CSVs
OUTPUT_DIR = project_root / "data" / "raw"


def _create_agents(config: SimulationConfig) -> List[BaseAgent]:
    """
    Factory: create agents based on config.agent_type.

    Supports OccupancyRuleAgent (default), RandomAgent, and RLAgent.
    """
    agents: List[BaseAgent] = []
    for i in range(config.num_landlords):
        if config.agent_type == "RLAgent":
            agents.append(RLAgent(
                landlord_id=i,
                initial_price=config.initial_rent,
                model_path=config.rl_model_path,
                num_tenants=config.num_tenants,
                num_landlords=config.num_landlords,
            ))
        elif config.agent_type == "RandomAgent":
            agents.append(RandomAgent(
                landlord_id=i,
                initial_price=config.initial_rent,
                seed=config.seed + i,
            ))
        else:
            # Default: OccupancyRuleAgent
            agents.append(OccupancyRuleAgent(
                landlord_id=i,
                initial_price=config.initial_rent,
                target_occupancy=config.target_occupancy,
                num_landlords=config.num_landlords,
            ))
    return agents


def run_simulation(
    config: SimulationConfig,
    output_name: str,
    progress_callback,
    done_callback,
) -> None:
    """
    Run simulation with the given config and write CSVs.

    Args:
        config: Simulation parameters
        output_name: Base filename for CSVs (no extension)
        progress_callback: Called with (step, total_steps) for UI updates
        done_callback: Called with (success: bool, message: str) when complete
    """
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        tenant_path = OUTPUT_DIR / f"{output_name}_tenant.csv"
        market_path = OUTPUT_DIR / f"{output_name}_market.csv"

        # Initialize engine with config
        engine = PhysicsEngine(config=config)

        # Create agents using factory based on config.agent_type
        agents: List[BaseAgent] = _create_agents(config)

        # Open CSVs and run simulation
        with open(tenant_path, "w", newline="") as tf, \
             open(market_path, "w", newline="") as mf:

            tw = csv.writer(tf)
            mw = csv.writer(mf)

            # Headers
            tw.writerow([
                "timestep", "tenant_id", "income", "current_rent",
                "landlord_id", "lease_timer", "brand_pref", "commute_cost",
            ])
            mw.writerow([
                "timestep", "landlord_id", "price", "occupancy",
                "revenue", "moves", "vacancies", "market_vacancy_rate",
            ])

            for step in range(config.num_steps):
                # Get prices from agents
                prices = np.array(
                    [a.get_price() for a in agents], dtype=np.float32
                )

                # Physics step
                result = engine.step(prices)
                market_vacancy = result.vacancies / config.num_tenants

                # Write tenant state
                tenants = engine.tenants
                for tid in range(config.num_tenants):
                    tw.writerow([
                        step, tid,
                        tenants[tid, INCOME],
                        tenants[tid, CURRENT_RENT],
                        int(tenants[tid, LANDLORD_ID]),
                        int(tenants[tid, LEASE_TIMER]),
                        tenants[tid, BRAND_PREF],
                        tenants[tid, COMMUTE_COST],
                    ])

                # Write market state
                for lid, agent in enumerate(agents):
                    mw.writerow([
                        step, lid, agent.get_price(),
                        result.occupancy[lid], result.revenue[lid],
                        result.moves, result.vacancies, market_vacancy,
                    ])

                # Agent decisions for next step
                market_mean_price = float(np.mean(prices))
                for i, agent in enumerate(agents):
                    # Provide extra state to RLAgent before act()
                    if isinstance(agent, RLAgent):
                        my_tenant_count = result.occupancy[i] * config.num_tenants
                        expiring = engine.get_expiring_leases(i)
                        expiry_risk = expiring / (my_tenant_count + 1.0)
                        agent.set_market_state(expiry_risk, market_mean_price)

                    action = agent.act(
                        occupancy=result.occupancy[i],
                        revenue=result.revenue[i],
                        market_vacancy=market_vacancy,
                    )
                    agent.apply_action(action)

                # Report progress
                progress_callback(step + 1, config.num_steps)

        # Report sizes
        t_mb = tenant_path.stat().st_size / (1024 * 1024)
        m_mb = market_path.stat().st_size / (1024 * 1024)

        # Generate analysis plots
        progress_callback(-1, -1)  # Signal "Analyzing..." to GUI
        analysis_dir = OUTPUT_DIR / f"{output_name}_analysis"
        generate_report(
            tenant_csv=tenant_path,
            market_csv=market_path,
            output_dir=analysis_dir,
            config=config,
        )
        n_plots = len(list(analysis_dir.glob("*.png")))

        msg = (
            f"Saved to data/raw/:\n"
            f"  {tenant_path.name} ({t_mb:.1f} MB)\n"
            f"  {market_path.name} ({m_mb:.2f} MB)\n"
            f"  {analysis_dir.name}/ ({n_plots} plots + summary)"
        )
        done_callback(True, msg)

    except Exception as e:
        done_callback(False, str(e))


class SimulationGUI:
    """Tkinter GUI for configuring and running simulations."""

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("MARL Housing Market Simulation")
        root.resizable(False, False)

        # Store entry widgets keyed by parameter name
        self.entries: dict[str, tk.Entry] = {}

        self._build_ui()

    def _build_ui(self) -> None:
        """Build the full form layout."""
        # Main padding frame
        main = ttk.Frame(self.root, padding=16)
        main.grid(row=0, column=0, sticky="nsew")

        row = 0

        # --- Title ---
        ttk.Label(main, text="MARL Housing Market Simulation",
                  font=("Helvetica", 14, "bold")).grid(
            row=row, column=0, columnspan=2, pady=(0, 12))
        row += 1

        # --- Market Structure ---
        row = self._add_section(main, "Market Structure", row)
        row = self._add_field(main, "Num Landlords", "num_landlords", "5", row)
        row = self._add_field(main, "Num Tenants", "num_tenants", "1000", row)
        row = self._add_field(main, "Num Steps (months)", "num_steps", "120", row)

        # --- Economic Parameters ---
        row = self._add_section(main, "Economic Parameters", row)
        row = self._add_field(main, "Avg Yearly Income ($)", "avg_yearly_income", "65000", row)
        row = self._add_field(main, "Initial Rent ($/mo)", "initial_rent", "1000", row)
        row = self._add_field(main, "Marginal Cost ($/mo)", "marginal_cost", "350", row)
        row = self._add_field(main, "Moving Cost ($)", "moving_cost", "1500", row)

        # --- Agent Behavior ---
        row = self._add_section(main, "Agent Behavior", row)

        # Agent type dropdown
        ttk.Label(main, text="Agent Type").grid(row=row, column=0, sticky="w", padx=(8, 8))
        self.agent_type_var = tk.StringVar(value="OccupancyRuleAgent")
        agent_combo = ttk.Combobox(
            main, textvariable=self.agent_type_var, width=17,
            values=["OccupancyRuleAgent", "RLAgent", "RandomAgent"],
            state="readonly",
        )
        agent_combo.grid(row=row, column=1, sticky="e", padx=(0, 8), pady=2)
        agent_combo.bind("<<ComboboxSelected>>", self._on_agent_type_changed)
        row += 1

        # Model path (only relevant for RLAgent)
        self._model_path_label = ttk.Label(main, text="Model Path (.zip)")
        self._model_path_label.grid(row=row, column=0, sticky="w", padx=(8, 8))
        self._model_path_entry = ttk.Entry(main, width=20)
        self._model_path_entry.insert(0, "")
        self._model_path_entry.grid(row=row, column=1, sticky="e", padx=(0, 8), pady=2)
        self.entries["rl_model_path"] = self._model_path_entry
        # Initially hidden since default is OccupancyRuleAgent
        self._model_path_label.grid_remove()
        self._model_path_entry.grid_remove()
        row += 1

        row = self._add_field(main, "Target Vacancy Rate", "target_vacancy_rate", "0.07", row)
        row = self._add_field(main, "Logit Temperature", "logit_temperature", "1.0", row)
        row = self._add_field(main, "Quality Baseline", "quality_baseline", "1.0", row)

        # --- Output ---
        row = self._add_section(main, "Output", row)
        row = self._add_field(main, "CSV Filename", "csv_filename", "experiment1", row)
        row = self._add_field(main, "Random Seed", "seed", "42", row)

        # --- Run button ---
        self.run_btn = ttk.Button(main, text="Run Simulation", command=self._on_run)
        self.run_btn.grid(row=row, column=0, columnspan=2, pady=(12, 4))
        row += 1

        # --- Progress bar ---
        self.progress = ttk.Progressbar(main, length=300, mode="determinate")
        self.progress.grid(row=row, column=0, columnspan=2, pady=4)
        row += 1

        # --- Status label ---
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(main, textvariable=self.status_var, foreground="gray").grid(
            row=row, column=0, columnspan=2, pady=(0, 4))

    def _add_section(self, parent: ttk.Frame, title: str, row: int) -> int:
        """Add a section header to the form."""
        ttk.Separator(parent, orient="horizontal").grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        row += 1
        ttk.Label(parent, text=title, font=("Helvetica", 11, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(2, 4))
        return row + 1

    def _add_field(
        self, parent: ttk.Frame, label: str, key: str, default: str, row: int
    ) -> int:
        """Add a labeled input field to the form."""
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(8, 8))
        entry = ttk.Entry(parent, width=20)
        entry.insert(0, default)
        entry.grid(row=row, column=1, sticky="e", padx=(0, 8), pady=2)
        self.entries[key] = entry
        return row + 1

    def _on_agent_type_changed(self, event=None) -> None:
        """Show/hide model path field based on agent type selection."""
        if self.agent_type_var.get() == "RLAgent":
            self._model_path_label.grid()
            self._model_path_entry.grid()
        else:
            self._model_path_label.grid_remove()
            self._model_path_entry.grid_remove()

    def _get_config(self) -> SimulationConfig:
        """Parse form values into a SimulationConfig."""
        return SimulationConfig(
            num_tenants=int(self.entries["num_tenants"].get()),
            num_landlords=int(self.entries["num_landlords"].get()),
            num_steps=int(self.entries["num_steps"].get()),
            avg_yearly_income=float(self.entries["avg_yearly_income"].get()),
            initial_rent=float(self.entries["initial_rent"].get()),
            marginal_cost=float(self.entries["marginal_cost"].get()),
            moving_cost=float(self.entries["moving_cost"].get()),
            target_vacancy_rate=float(self.entries["target_vacancy_rate"].get()),
            logit_temperature=float(self.entries["logit_temperature"].get()),
            quality_baseline=float(self.entries["quality_baseline"].get()),
            agent_type=self.agent_type_var.get(),
            rl_model_path=self.entries["rl_model_path"].get().strip(),
            seed=int(self.entries["seed"].get()),
        )

    def _on_run(self) -> None:
        """Handle Run button click."""
        # Validate inputs
        try:
            config = self._get_config()
        except (ValueError, KeyError) as e:
            messagebox.showerror("Invalid Input", f"Check your inputs:\n{e}")
            return

        csv_name = self.entries["csv_filename"].get().strip()
        if not csv_name:
            messagebox.showerror("Invalid Input", "CSV filename cannot be empty.")
            return

        # Disable button and reset progress
        self.run_btn.state(["disabled"])
        self.progress["value"] = 0
        self.progress["maximum"] = config.num_steps
        self.status_var.set("Running...")

        # Run simulation in background thread to keep UI responsive
        thread = threading.Thread(
            target=run_simulation,
            args=(config, csv_name, self._on_progress, self._on_done),
            daemon=True,
        )
        thread.start()

    def _on_progress(self, step: int, total: int) -> None:
        """Update progress bar from worker thread."""
        self.root.after(0, self._update_progress, step, total)

    def _update_progress(self, step: int, total: int) -> None:
        """Thread-safe progress update."""
        if step == -1:
            # Analysis phase
            self.status_var.set("Generating analysis plots...")
        else:
            self.progress["value"] = step
            self.status_var.set(f"Step {step}/{total}")

    def _on_done(self, success: bool, message: str) -> None:
        """Handle simulation completion from worker thread."""
        self.root.after(0, self._finish, success, message)

    def _finish(self, success: bool, message: str) -> None:
        """Thread-safe completion handler."""
        self.run_btn.state(["!disabled"])
        if success:
            self.status_var.set("Complete!")
            messagebox.showinfo("Simulation Complete", message)
        else:
            self.status_var.set("Error")
            messagebox.showerror("Simulation Error", message)


def main():
    root = tk.Tk()
    SimulationGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
