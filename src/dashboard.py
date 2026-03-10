"""
Rich-based live terminal dashboard for training progress.

Uses the Rich library to render a beautiful, live-updating panel with
progress bar, training metrics, and epoch-level market statistics.
Works as an SB3 callback — drop into any .learn() call.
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


def _fmt_time(seconds: float) -> str:
    """Format seconds into a human-readable string."""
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
    """Format step count compactly: 1,200,000 -> 1.2M."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


class DashboardCallback(BaseCallback):
    """
    SB3 callback that renders a live Rich dashboard during training.

    Creates a bordered panel with:
      - Progress bar with percentage and step counts
      - Training metrics (FPS, explained variance, loss, PG loss)
      - Elapsed / remaining time
      - Last epoch market metrics (prices, HHI, vacancy, etc.)

    The display auto-refreshes in-place using Rich's Live context.
    On training end, the panel border turns green and status shows "done".

    Usage:
        dashboard = DashboardCallback(
            total_timesteps=1_000_000,
            phase_name="Phase A: Independent IPPO",
            epoch_num=3,
            total_epochs=15,
            epoch_metrics=last_epoch_dict,
        )
        model.learn(total_timesteps=1_000_000, callback=dashboard)
    """

    def __init__(
        self,
        total_timesteps: int,
        phase_name: str,
        epoch_metrics: Optional[dict] = None,
        epoch_num: Optional[int] = None,
        total_epochs: Optional[int] = None,
        min_update_interval: float = 0.3,
    ):
        super().__init__(verbose=0)
        self._total = total_timesteps
        self._phase = phase_name
        self._epoch_metrics = epoch_metrics or {}
        self._epoch_num = epoch_num
        self._total_epochs = total_epochs
        self._min_interval = min_update_interval
        self._start_time: float = 0.0
        self._last_render: float = 0.0
        self._console = Console()
        self._live: Optional[Live] = None
        self._live_metrics: dict = {}  # Updated each rollout from env infos

    # -- SB3 callback hooks ------------------------------------------------

    def _on_training_start(self) -> None:
        self._start_time = time.perf_counter()
        self._last_render = 0.0
        self._live = Live(
            self._build_panel(),
            console=self._console,
            refresh_per_second=4,
            transient=False,
            redirect_stdout=True,
            redirect_stderr=True,
        )
        self._live.start()

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> bool:
        now = time.perf_counter()
        if now - self._last_render < self._min_interval:
            return True
        self._last_render = now

        # Extract live market data from env infos
        self._update_live_metrics()

        if self._live:
            self._live.update(self._build_panel())
        return True

    def _update_live_metrics(self) -> None:
        """Pull price/vacancy data from the most recent env step infos."""
        try:
            infos = self.locals.get("infos")
            if not infos:
                return
            # infos is a list of dicts (one per vec env) or a dict of dicts (PettingZoo)
            info = infos[0] if isinstance(infos, (list, tuple)) else infos
            # For PettingZoo wrapped envs, info might be nested
            if isinstance(info, dict) and "mean_price" not in info:
                # Try to get from first agent's info (SuperSuit wrapping)
                for v in info.values():
                    if isinstance(v, dict) and "mean_price" in v:
                        info = v
                        break
            if isinstance(info, dict):
                for key in ("mean_price", "adopted_mean_price",
                            "independent_mean_price", "vacancy_rate"):
                    if key in info:
                        self._live_metrics[key] = info[key]
        except (AttributeError, IndexError, KeyError, TypeError):
            pass

    def _on_training_end(self) -> None:
        if self._live:
            self._live.update(self._build_panel(final=True))
            self._live.stop()
            self._live = None

    # -- Display building --------------------------------------------------

    def _build_panel(self, final: bool = False) -> Panel:
        """Build the complete Rich panel renderable."""
        elapsed = time.perf_counter() - self._start_time if self._start_time else 0
        steps = self.num_timesteps if hasattr(self, "num_timesteps") and self.num_timesteps else 0
        fps = int(steps / max(elapsed, 0.01))
        pct = min(steps / max(self._total, 1), 1.0)
        remaining = (self._total - steps) / max(fps, 1) if fps > 0 else 0

        elements: list[Any] = []

        # ── Header line ──
        header_parts = []
        if self._epoch_num is not None and self._total_epochs is not None:
            header_parts.append(f"[bold]Epoch {self._epoch_num}/{self._total_epochs}[/]")
        if final:
            header_parts.append("[bold green]done[/]")
        else:
            header_parts.append("[yellow]training[/]")
        elements.append(Text.from_markup("  ".join(header_parts)))
        elements.append(Text(""))

        # ── Progress bar ──
        bar = ProgressBar(total=self._total, completed=steps, width=40)
        step_text = Text.from_markup(
            f"  {pct * 100:5.1f}%   [bold]{_fmt_steps(steps)}[/] / {_fmt_steps(self._total)} steps"
        )
        elements.append(bar)
        elements.append(step_text)
        elements.append(Text(""))

        # ── Training metrics (two-column table) ──
        metrics = Table(
            show_header=False, show_edge=True, border_style="dim",
            padding=(0, 1), expand=True,
        )
        metrics.add_column("label_l", style="bold cyan", min_width=12)
        metrics.add_column("value_l", min_width=12)
        metrics.add_column("label_r", style="bold cyan", min_width=12)
        metrics.add_column("value_r", min_width=12)

        expl_var = self._get_logger_value("train/explained_variance")
        loss = self._get_logger_value("train/loss")
        pg_loss = self._get_logger_value("train/policy_gradient_loss")

        # Row 1: FPS + Expl.Var
        ev_str = ""
        if expl_var is not None:
            color = "green" if expl_var > 0.8 else "yellow" if expl_var > 0.5 else "red"
            ev_str = f"[{color}]{expl_var:.3f}[/]"
        metrics.add_row("FPS", f"{fps:,}", "Expl.Var", ev_str)

        # Row 2: Loss + PG Loss
        loss_str = f"{loss:.1f}" if loss is not None else ""
        pg_str = f"{pg_loss:.4f}" if pg_loss is not None else ""
        metrics.add_row("Loss", loss_str, "PG Loss", pg_str)

        # Row 3: Elapsed + Remaining
        time_left = _fmt_time(remaining) if not final else "[green]--[/]"
        metrics.add_row("Elapsed", _fmt_time(elapsed), "Remaining", time_left)

        elements.append(metrics)

        # ── Live market data (from current training rollout) ──
        lm = self._live_metrics
        if lm:
            elements.append(Text(""))
            live_parts = []
            if "adopted_mean_price" in lm and "independent_mean_price" in lm:
                live_parts.append(
                    f"[bold]Adopted:[/] ${lm['adopted_mean_price']:,.0f}  "
                    f"[bold]Indep:[/] ${lm['independent_mean_price']:,.0f}"
                )
            elif "mean_price" in lm:
                live_parts.append(f"[bold]Mean Price:[/] ${lm['mean_price']:,.0f}")
            if "vacancy_rate" in lm:
                live_parts.append(f"[bold]Vacancy:[/] {lm['vacancy_rate']:.1%}")
            if live_parts:
                elements.append(Text.from_markup(
                    "  [dim]Live:[/]  " + "   ".join(live_parts)
                ))

        # ── Epoch metrics (from last completed epoch) ──
        m = self._epoch_metrics
        if m:
            elements.append(Text(""))
            epoch_tbl = Table(
                title="[bold]Last Epoch[/]",
                show_header=False, show_edge=True,
                border_style="dim blue",
                padding=(0, 1), expand=True,
            )
            epoch_tbl.add_column("label_l", style="bold", min_width=10)
            epoch_tbl.add_column("value_l", min_width=10)
            epoch_tbl.add_column("label_r", style="bold", min_width=10)
            epoch_tbl.add_column("value_r", min_width=10)

            # Row 1: Prices
            adopted = m.get("adopted_mean_price")
            indep = m.get("independent_mean_price")
            epoch_tbl.add_row(
                "Adopted" if adopted is not None else "Mean Price",
                f"${adopted:,.0f}" if adopted is not None else f"${m.get('mean_price', 0):,.0f}",
                "Independent" if indep is not None else "",
                f"${indep:,.0f}" if indep is not None else "",
            )

            # Row 2: Spread + Vacancy
            spread = m.get("price_spread")
            vacancy = m.get("vacancy_rate")
            epoch_tbl.add_row(
                "Spread", f"{spread:+.1%}" if spread is not None else "",
                "Vacancy", f"{vacancy:.1%}" if vacancy is not None else "",
            )

            # Row 3: HHI + Price CV
            hhi = m.get("hhi")
            cv = m.get("price_cv")
            epoch_tbl.add_row(
                "HHI", f"{hhi:.4f}" if hhi is not None else "",
                "Price CV", f"{cv:.4f}" if cv is not None else "",
            )

            elements.append(epoch_tbl)

        # ── Build panel ──
        title = f"[bold]{self._phase}[/]"
        border = "green" if final else "blue"

        return Panel(
            Group(*elements),
            title=title,
            border_style=border,
            padding=(1, 2),
        )

    def _get_logger_value(self, key: str):
        """Safely read a value from the SB3 logger."""
        try:
            return self.logger.name_to_value.get(key)
        except AttributeError:
            return None
