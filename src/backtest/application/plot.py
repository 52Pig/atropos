"""Plotting engine with guarded matplotlib import.

Generates PNG charts for the HTML report. If matplotlib is not available,
degraded gracefully (returns empty strings, report shows text-only tables).
"""

import base64
import io
import os
from datetime import date as DateType
from typing import Optional

try:
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    HAS_MPL = True
except ImportError:
    HAS_MPL = False


class PlotEngine:
    """Generates chart images for backtest reports."""

    def __init__(self, output_dir: str = "", dpi: int = 100):
        self.output_dir = output_dir
        self.dpi = dpi

    def equity_curve(
        self,
        nav_values: list[float],
        nav_dates: Optional[list[DateType]] = None,
        title: str = "Equity Curve",
    ) -> str:
        """Generate equity curve chart. Returns base64 data URI or file path."""
        if not HAS_MPL or not nav_values:
            return ""

        fig, ax = plt.subplots(figsize=(10, 5))
        if nav_dates and len(nav_dates) == len(nav_values):
            ax.plot(nav_dates, nav_values, linewidth=1.2, color="#1a1a2e")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            fig.autofmt_xdate()
        else:
            ax.plot(nav_values, linewidth=1.2, color="#1a1a2e")

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel("NAV (CNY)")
        ax.grid(True, alpha=0.3)
        ax.fill_between(
            range(len(nav_values)),
            nav_values,
            min(nav_values),
            alpha=0.1,
            color="#1a1a2e",
        )

        return self._save_or_encode(fig, "equity_curve")

    def drawdown_chart(
        self,
        nav_values: list[float],
        nav_dates: Optional[list[DateType]] = None,
    ) -> str:
        """Generate underwater drawdown chart."""
        if not HAS_MPL or not nav_values:
            return ""

        # Compute drawdown series
        peak = nav_values[0]
        dd = []
        for nav in nav_values:
            if nav > peak:
                peak = nav
            dd_val = (peak - nav) / peak if peak > 0 else 0
            dd.append(-dd_val * 100)

        fig, ax = plt.subplots(figsize=(10, 3))
        if nav_dates and len(nav_dates) == len(dd):
            ax.fill_between(nav_dates, dd, 0, color="#e74c3c", alpha=0.4)
            ax.plot(nav_dates, dd, linewidth=0.8, color="#e74c3c")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            fig.autofmt_xdate()
        else:
            ax.fill_between(range(len(dd)), dd, 0, color="#e74c3c", alpha=0.4)
            ax.plot(dd, linewidth=0.8, color="#e74c3c")

        ax.set_title("Drawdown", fontsize=12, fontweight="bold")
        ax.set_ylabel("Drawdown (%)")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.3)

        return self._save_or_encode(fig, "drawdown")

    def monthly_returns_heatmap(
        self,
        daily_returns: list[float],
        nav_dates: Optional[list[DateType]] = None,
    ) -> str:
        """Generate a monthly returns heatmap/table.

        Since we're avoiding heavy dependencies, this produces a simple
        monthly bar chart instead of a true heatmap.
        """
        if not HAS_MPL or not daily_returns:
            return ""

        if not nav_dates or len(nav_dates) != len(daily_returns):
            return ""

        # Aggregate into monthly returns
        monthly: dict[str, float] = {}
        for i, d in enumerate(nav_dates):
            key = f"{d.year}-{d.month:02d}"
            if key not in monthly:
                monthly[key] = 0.0
            monthly[key] = (1 + monthly[key]) * (1 + daily_returns[i]) - 1

        months = list(monthly.keys())
        returns = [monthly[m] * 100 for m in months]

        fig, ax = plt.subplots(figsize=(10, 4))
        colors = ["#e74c3c" if r > 0 else "#27ae60" for r in returns]
        ax.bar(months, returns, color=colors, alpha=0.7)

        ax.set_title("Monthly Returns", fontsize=12, fontweight="bold")
        ax.set_ylabel("Return (%)")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(True, axis="y", alpha=0.3)

        # Only show every Nth label to avoid crowding
        n_labels = max(1, len(months) // 12)
        for i, label in enumerate(ax.get_xticklabels()):
            if i % n_labels != 0:
                label.set_visible(False)

        fig.autofmt_xdate()
        plt.tight_layout()

        return self._save_or_encode(fig, "monthly_returns")

    def _save_or_encode(self, fig, name: str) -> str:
        """Save figure to file or return as base64 data URI."""
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, f"{name}.png")
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
            plt.close(fig)
            return path

        # Encode as base64 for inline HTML
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/png;base64,{b64}"
