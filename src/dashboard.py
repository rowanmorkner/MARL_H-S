"""
Persistent Rich terminal dashboard for the entire simulation lifecycle.

One dashboard pops up at the start and stays in-place through control
training, treatment training (with alternating epochs), evaluation,
and plotting.  When training completes it prints a final summary and
disappears.

Usage (orchestrator):
    with SimulationDashboard(num_landlords=30, treatment_mode="partial") as dash:
        cb = dash.make_callback(total_timesteps, "Control IPPO")
        model.learn(total_timesteps, callback=cb)
        ...

Usage (standalone):
    cb = DashboardCallback(total_timesteps=1_000_000, phase_name="Control IPPO")
    model.learn(total_timesteps=1_000_000, callback=cb)
"""

from __future__ import annotations

import time
from typing import Any, Optional

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from stable_baselines3.common.callbacks import BaseCallback


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_time(seconds: float) -> str:
    if seconds < 0:
        return "0s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m{s:02d}s"
    h, rem = divmod(int(seconds), 3600)
    m = rem // 60
    return f"{h}h{m:02d}m"


def _fmt_steps(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


# ---------------------------------------------------------------------------
# SimulationDashboard — the single persistent Live panel
# ---------------------------------------------------------------------------

class SimulationDashboard:
    """Single persistent dashboard for an entire simulation run."""

    def __init__(
        self,
        num_landlords: int = 0,
        treatment_mode: str = "",
        num_tenants: int = 1000,
        num_adopted: int | None = None,
    ):
        self._console = Console()
        self._live: Optional[Live] = None

        # Static config
        self._N = num_landlords
        self._mode = treatment_mode
        self._T = num_tenants
        self._K = num_adopted

        # Phase
        self._phase = ""
        self._phase_steps = 0
        self._phase_total = 0
        self._phase_start = 0.0
        self._epoch: Optional[int] = None
        self._total_epochs: Optional[int] = None
        self._status = "starting"

        # Training metrics (per rollout)
        self._fps = 0
        self._loss: Optional[float] = None
        self._expl_var: Optional[float] = None
        self._pg_loss: Optional[float] = None

        # Live market metrics
        self._market: dict[str, float] = {}

        # Epoch history
        self._epoch_history: list[dict] = []

        # Timing
        self._start_time = 0.0
        self._control_time: Optional[float] = None
        self._treatment_time: Optional[float] = None

    # -- Context manager ----------------------------------------------------

    def __enter__(self) -> SimulationDashboard:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def start(self) -> None:
        self._start_time = time.perf_counter()
        self._live = Live(
            self._render(),
            console=self._console,
            refresh_per_second=4,
            transient=True,
            redirect_stdout=True,
            redirect_stderr=True,
        )
        self._live.start()

    def stop(self) -> None:
        if self._live:
            self._status = "done"
            self._live.update(self._render())
            self._live.stop()
            self._live = None
            self._console.print(self._render(final=True))

    # -- Public update API --------------------------------------------------

    def set_phase(
        self,
        name: str,
        total_steps: int = 0,
        epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> None:
        self._phase = name
        self._phase_steps = 0
        self._phase_total = total_steps
        self._phase_start = time.perf_counter()
        if epoch is not None:
            self._epoch = epoch
        if total_epochs is not None:
            self._total_epochs = total_epochs
        self._status = "running"
        self._fps = 0
        self._loss = None
        self._expl_var = None
        self._pg_loss = None
        self._refresh()

    def set_status(self, status: str) -> None:
        self._status = status
        self._refresh()

    def update_training(self, steps: int, logger: Any = None) -> None:
        elapsed = time.perf_counter() - self._phase_start
        self._phase_steps = steps
        self._fps = int(steps / max(elapsed, 0.01))
        if logger is not None:
            nv = getattr(logger, "name_to_value", {})
            self._expl_var = nv.get("train/explained_variance")
            self._loss = nv.get("train/loss")
            self._pg_loss = nv.get("train/policy_gradient_loss")
        self._refresh()

    def update_market(self, **kwargs: float) -> None:
        self._market.update(kwargs)

    def add_epoch_result(self, record: dict) -> None:
        self._epoch_history.append(record)
        self._refresh()

    def set_timing(
        self,
        control_time: float | None = None,
        treatment_time: float | None = None,
    ) -> None:
        if control_time is not None:
            self._control_time = control_time
        if treatment_time is not None:
            self._treatment_time = treatment_time
        self._refresh()

    def make_callback(
        self,
        total_timesteps: int,
        phase_name: str,
        epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> DashboardCallback:
        return DashboardCallback(
            total_timesteps=total_timesteps,
            phase_name=phase_name,
            dashboard=self,
            epoch_num=epoch,
            total_epochs=total_epochs,
        )

    # -- Rendering ----------------------------------------------------------

    def _refresh(self) -> None:
        if self._live:
            self._live.update(self._render())

    def _render(self, final: bool = False) -> Panel:
        elements: list[Any] = []
        total_elapsed = time.perf_counter() - self._start_time if self._start_time else 0

        # ── Row 1: Phase + Epoch + Status ──
        parts = []
        if self._phase:
            parts.append(f"[bold]{self._phase}[/]")
        if self._epoch is not None and self._total_epochs is not None:
            parts.append(f"[dim]Epoch[/] [bold]{self._epoch}[/][dim]/{self._total_epochs}[/]")
        status_style = {
            "running": "[yellow]running[/]",
            "evaluating": "[cyan]evaluating[/]",
            "converged": "[green]converged[/]",
            "done": "[bold green]done[/]",
            "starting": "[dim]starting[/]",
        }.get(self._status, f"[yellow]{self._status}[/]")
        parts.append(status_style)
        elements.append(Text.from_markup("    ".join(parts)))

        # ── Row 2: Progress bar (only if there is a total) ──
        if self._phase_total > 0:
            elements.append(Text(""))
            bar = ProgressBar(
                total=self._phase_total, completed=self._phase_steps, width=40,
            )
            pct = min(self._phase_steps / max(self._phase_total, 1), 1.0)
            step_line = Text.from_markup(
                f"  {pct * 100:5.1f}%   [bold]{_fmt_steps(self._phase_steps)}[/]"
                f" / {_fmt_steps(self._phase_total)} steps"
            )
            elements.append(bar)
            elements.append(step_line)

        # ── Training metrics table ──
        if self._fps > 0 or self._loss is not None:
            elements.append(Text(""))
            phase_elapsed = time.perf_counter() - self._phase_start
            remaining = (
                (self._phase_total - self._phase_steps) / max(self._fps, 1)
                if self._fps > 0 and self._phase_total > 0
                else 0
            )

            tbl = Table(
                show_header=False, show_edge=True, border_style="dim",
                padding=(0, 1), expand=True,
            )
            tbl.add_column("ll", style="bold cyan", min_width=12)
            tbl.add_column("lv", min_width=12)
            tbl.add_column("rl", style="bold cyan", min_width=12)
            tbl.add_column("rv", min_width=12)

            ev_str = ""
            if self._expl_var is not None:
                c = "green" if self._expl_var > 0.8 else "yellow" if self._expl_var > 0.5 else "red"
                ev_str = f"[{c}]{self._expl_var:.3f}[/]"
            tbl.add_row("FPS", f"{self._fps:,}", "Expl.Var", ev_str)

            loss_str = f"{self._loss:.1f}" if self._loss is not None else ""
            pg_str = f"{self._pg_loss:.4f}" if self._pg_loss is not None else ""
            tbl.add_row("Loss", loss_str, "PG Loss", pg_str)

            time_left = _fmt_time(remaining) if not final and self._status != "done" else "[green]--[/]"
            tbl.add_row("Elapsed", _fmt_time(phase_elapsed), "Remaining", time_left)
            elements.append(tbl)

        # ── Live market metrics ──
        m = self._market
        if m:
            elements.append(Text(""))
            live_parts: list[str] = []
            if "adopted_mean_price" in m and "independent_mean_price" in m:
                live_parts.append(
                    f"[bold]Adopted:[/] ${m['adopted_mean_price']:,.0f}  "
                    f"[bold]Indep:[/] ${m['independent_mean_price']:,.0f}"
                )
            elif "mean_price" in m:
                live_parts.append(f"[bold]Mean Price:[/] ${m['mean_price']:,.0f}")
            if "vacancy_rate" in m:
                live_parts.append(f"[bold]Vacancy:[/] {m['vacancy_rate']:.1%}")
            if "compliance_rate" in m:
                live_parts.append(f"[bold]Compliance:[/] {m['compliance_rate']:.1%}")
            if live_parts:
                elements.append(Text.from_markup("  " + "    ".join(live_parts)))

        # ── Epoch history table (last 6 rows) ──
        hist = self._epoch_history
        if hist:
            elements.append(Text(""))
            htbl = Table(
                show_header=True, show_edge=True,
                border_style="dim blue", padding=(0, 1), expand=True,
            )
            htbl.add_column("#", style="bold", justify="right", width=3)
            # Detect available columns from the first record
            has_ippo = "landlord_mean_reward" in hist[0] or "ippo_training_time_s" in hist[0]
            has_hub = "hub_mean_reward" in hist[0]
            has_compliance = "compliance_rate" in hist[0]

            if has_ippo:
                htbl.add_column("IPPO Rew", justify="right", width=9)
            if has_hub:
                htbl.add_column("Hub Rew", justify="right", width=9)
            if has_compliance:
                htbl.add_column("Comply", justify="right", width=7)
            htbl.add_column("Mean $", justify="right", width=8)
            htbl.add_column("PCV", justify="right", width=6)
            htbl.add_column("Vac", justify="right", width=5)
            htbl.add_column("Time", justify="right", width=7)

            for rec in hist[-6:]:
                row: list[str] = [str(rec.get("outer_epoch", 0) + 1)]
                if has_ippo:
                    v = rec.get("landlord_mean_reward")
                    row.append(f"{v:.4f}" if v is not None else "")
                if has_hub:
                    v = rec.get("hub_mean_reward")
                    row.append(f"{v:.4f}" if v is not None else "")
                if has_compliance:
                    v = rec.get("compliance_rate")
                    row.append(f"{v:.1%}" if v is not None else "")
                v = rec.get("mean_price")
                row.append(f"${v:,.0f}" if v is not None else "")
                v = rec.get("price_cv")
                row.append(f"{v:.4f}" if v is not None else "")
                v = rec.get("vacancy_rate")
                row.append(f"{v:.1%}" if v is not None else "")
                v = rec.get("epoch_time_s")
                row.append(_fmt_time(v) if v is not None else "")
                htbl.add_row(*row)
            elements.append(htbl)

        # ── Timing footer ──
        elements.append(Text(""))
        time_parts = [f"[bold]Total:[/] {_fmt_time(total_elapsed)}"]
        if self._control_time is not None:
            time_parts.append(f"[bold]Control:[/] {_fmt_time(self._control_time)}")
        if self._treatment_time is not None:
            time_parts.append(f"[bold]Treatment:[/] {_fmt_time(self._treatment_time)}")
        elements.append(Text.from_markup("  " + "     ".join(time_parts)))

        # ── Panel ──
        title_parts = []
        if self._N:
            title_parts.append(f"N={self._N}")
        if self._mode and self._mode != "control_only":
            label = self._mode
            if self._K is not None and self._mode == "partial":
                label = f"partial (K={self._K})"
            title_parts.append(label)
        elif self._mode == "control_only":
            title_parts.append("control only")
        title = " │ ".join(title_parts) if title_parts else "Simulation"

        border = "green" if final or self._status == "done" else "blue"
        return Panel(
            Group(*elements),
            title=f"[bold]{title}[/]",
            border_style=border,
            padding=(1, 2),
        )


# ---------------------------------------------------------------------------
# DashboardCallback — thin SB3 callback that feeds a SimulationDashboard
# ---------------------------------------------------------------------------

class DashboardCallback(BaseCallback):
    """
    SB3 callback that updates a SimulationDashboard during model.learn().

    If no dashboard is provided, a standalone one is created and managed
    automatically (start on training start, stop on training end).
    """

    def __init__(
        self,
        total_timesteps: int,
        phase_name: str,
        dashboard: SimulationDashboard | None = None,
        epoch_num: int | None = None,
        total_epochs: int | None = None,
        epoch_metrics: dict | None = None,
        min_update_interval: float = 0.3,
    ):
        super().__init__(verbose=0)
        self._total = total_timesteps
        self._phase = phase_name
        self._epoch_num = epoch_num
        self._total_epochs = total_epochs
        self._min_interval = min_update_interval
        self._last_render = 0.0

        if dashboard is not None:
            self._dashboard = dashboard
            self._owns_dashboard = False
        else:
            self._dashboard = SimulationDashboard()
            self._owns_dashboard = True

    # -- SB3 hooks ----------------------------------------------------------

    def _on_training_start(self) -> None:
        if self._owns_dashboard:
            self._dashboard.start()
        self._dashboard.set_phase(
            self._phase, self._total, self._epoch_num, self._total_epochs,
        )

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> bool:
        now = time.perf_counter()
        if now - self._last_render < self._min_interval:
            return True
        self._last_render = now
        self._dashboard.update_training(self.num_timesteps, self.logger)
        self._extract_market_metrics()
        return True

    def _on_training_end(self) -> None:
        # Final update with latest metrics
        self._dashboard.update_training(self.num_timesteps, self.logger)
        if self._owns_dashboard:
            self._dashboard.stop()

    # -- Market extraction (same logic as before) ---------------------------

    def _extract_market_metrics(self) -> None:
        try:
            infos = self.locals.get("infos")
            if not infos:
                return
            info = infos[0] if isinstance(infos, (list, tuple)) else infos
            if isinstance(info, dict) and "mean_price" not in info:
                for v in info.values():
                    if isinstance(v, dict) and "mean_price" in v:
                        info = v
                        break
            if isinstance(info, dict):
                updates = {}
                for key in ("mean_price", "adopted_mean_price",
                            "independent_mean_price", "vacancy_rate",
                            "compliance_rate"):
                    if key in info:
                        updates[key] = info[key]
                if updates:
                    self._dashboard.update_market(**updates)
        except (AttributeError, IndexError, KeyError, TypeError):
            pass
