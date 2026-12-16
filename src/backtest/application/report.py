"""HTML report generation for backtest results.

Produces a self-contained HTML file with embedded CSS styling.
No external templating library or web framework required.
"""

import os

from .performance import summary_statistics
from .plot import PlotEngine


class ReportGenerator:
    """Generates an HTML performance report from backtest results."""

    def __init__(self, title: str = "Atropos Backtest Report"):
        self.title = title
        self._plot = PlotEngine()

    def generate(
        self,
        results: dict,
        output_path: str,
        benchmark_name: str = "CSI 300",
    ) -> str:
        """Generate an HTML report and write it to output_path.

        Args:
            results: backtest results from BacktestEngine.get_results()
            output_path: path for the HTML file
            benchmark_name: benchmark index name for display

        Returns:
            path to the generated report
        """
        nav_series = results.get("nav_series", [])
        daily_returns = results.get("daily_returns", [])
        trade_log = results.get("trade_log", [])
        stop_reason = results.get("stop_reason", "")

        # Flatten trade log if needed
        if trade_log and isinstance(trade_log[0], list):
            trades = trade_log[0]
        else:
            trades = trade_log

        # Extract NAV values
        nav_values = [v for _, v in nav_series] if nav_series else []
        nav_dates = [d for d, _ in nav_series] if nav_series else []

        # Compute statistics
        stats = summary_statistics(daily_returns, nav_values, trades)

        # Generate plots
        equity_plot = self._plot.equity_curve(nav_values, nav_dates, "Equity Curve")
        drawdown_plot = self._plot.drawdown_chart(nav_values, nav_dates)
        monthly_heatmap = self._plot.monthly_returns_heatmap(daily_returns, nav_dates)

        # Build HTML
        html = self._build_html(
            stats,
            equity_plot,
            drawdown_plot,
            monthly_heatmap,
            trades,
            stop_reason,
            benchmark_name,
        )

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)

        return output_path

    def _build_html(
        self,
        stats,
        equity_plot,
        drawdown_plot,
        monthly_heatmap,
        trades,
        stop_reason,
        benchmark_name,
    ) -> str:
        """Assemble the full HTML document."""
        plots_html = ""
        if equity_plot:
            plots_html += f'<div class="plot"><img src="{equity_plot}" /></div>'
        if drawdown_plot:
            plots_html += f'<div class="plot"><img src="{drawdown_plot}" /></div>'

        # Trade table
        trade_rows = ""
        for t in trades[:100]:  # limit to 100 trades
            trade_rows += f"""
            <tr>
                <td>{t.symbol}</td>
                <td>{t.entry_date}</td>
                <td>{t.exit_date}</td>
                <td>{t.entry_price:.2f}</td>
                <td>{t.exit_price:.2f}</td>
                <td>{t.quantity}</td>
                <td class="{"positive" if t.net_pnl > 0 else "negative"}">{t.net_pnl:,.0f}</td>
                <td>{t.return_pct:.2%}</td>
                <td>{t.holding_days}</td>
            </tr>"""

        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{self.title}</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f5f5f5; color: #333; line-height: 1.6; }}
.container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
.header {{ background: linear-gradient(135deg, #1a1a2e, #16213e);
          color: white; padding: 40px 20px; text-align: center; }}
.header h1 {{ font-size: 2em; margin-bottom: 10px; }}
.header p {{ opacity: 0.8; }}
.stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
               gap: 15px; margin: 20px 0; }}
.stat-card {{ background: white; border-radius: 8px; padding: 20px;
              box-shadow: 0 1px 3px rgba(0,0,0,0.1); text-align: center; }}
.stat-card .value {{ font-size: 1.8em; font-weight: 700; color: #1a1a2e; }}
.stat-card .label {{ font-size: 0.85em; color: #888; margin-top: 5px; }}
.positive {{ color: #e74c3c; }} .negative {{ color: #27ae60; }}
.plot {{ margin: 20px 0; text-align: center; }}
.plot img {{ max-width: 100%; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
table {{ width: 100%; border-collapse: collapse; margin: 20px 0;
         background: white; border-radius: 8px; overflow: hidden;
         box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
th, td {{ padding: 10px 15px; text-align: left; border-bottom: 1px solid #eee; }}
th {{ background: #1a1a2e; color: white; font-weight: 600; }}
tr:hover {{ background: #f8f9fa; }}
.section {{ background: white; border-radius: 8px; padding: 30px;
            margin: 20px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.section h2 {{ margin-bottom: 20px; color: #1a1a2e; }}
.footer {{ text-align: center; color: #999; padding: 40px; font-size: 0.85em; }}
</style>
</head>
<body>

<div class="header">
    <h1>{self.title}</h1>
    <p>Benchmark: {benchmark_name} | Stop Reason: {stop_reason or "End of period"}</p>
</div>

<div class="container">

    <div class="stats-grid">
        <div class="stat-card">
            <div class="value">{stats.get("total_return", 0):.2%}</div>
            <div class="label">Total Return</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("annual_return", 0):.2%}</div>
            <div class="label">Annual Return</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("annual_volatility", 0):.2%}</div>
            <div class="label">Annual Volatility</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("sharpe_ratio", 0):.2f}</div>
            <div class="label">Sharpe Ratio</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("max_drawdown", 0):.2%}</div>
            <div class="label">Max Drawdown</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("calmar_ratio", 0):.2f}</div>
            <div class="label">Calmar Ratio</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("sortino_ratio", 0):.2f}</div>
            <div class="label">Sortino Ratio</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("win_rate", 0):.2%}</div>
            <div class="label">Win Rate</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("total_trades", 0):,}</div>
            <div class="label">Total Trades</div>
        </div>
        <div class="stat-card">
            <div class="value">{stats.get("profit_loss_ratio", 0):.2f}</div>
            <div class="label">Profit/Loss Ratio</div>
        </div>
    </div>

    {plots_html}

    <div class="section">
        <h2>Trade History</h2>
        <table>
            <thead>
                <tr>
                    <th>Symbol</th><th>Entry</th><th>Exit</th>
                    <th>Entry Price</th><th>Exit Price</th>
                    <th>Qty</th><th>Net P&L</th><th>Return</th><th>Days</th>
                </tr>
            </thead>
            <tbody>
                {trade_rows}
            </tbody>
        </table>
        <p style="color:#888; text-align:center; margin-top:10px;">
            Showing {len(trades[:100])} of {len(trades)} trades
        </p>
    </div>

</div>

<div class="footer">
    Generated by Atropos Quantitative Backtesting System
</div>

</body>
</html>"""

    def generate_text_report(self, results: dict) -> str:
        """Generate a plain text summary report."""
        nav_series = results.get("nav_series", [])
        daily_returns = results.get("daily_returns", [])
        trade_log = results.get("trade_log", [])
        if trade_log and isinstance(trade_log[0], list):
            trades = trade_log[0]
        else:
            trades = trade_log
        nav_values = [v for _, v in nav_series]
        stats = summary_statistics(daily_returns, nav_values, trades)

        lines = [
            "=" * 60,
            "  Atropos Backtest Report",
            "=" * 60,
            "",
            f"  Total Return:      {stats.get('total_return', 0):.2%}",
            f"  Annual Return:     {stats.get('annual_return', 0):.2%}",
            f"  Annual Volatility: {stats.get('annual_volatility', 0):.2%}",
            f"  Sharpe Ratio:      {stats.get('sharpe_ratio', 0):.2f}",
            f"  Sortino Ratio:     {stats.get('sortino_ratio', 0):.2f}",
            f"  Max Drawdown:      {stats.get('max_drawdown', 0):.2%}",
            f"  Calmar Ratio:      {stats.get('calmar_ratio', 0):.2f}",
            f"  Win Rate:          {stats.get('win_rate', 0):.2%}",
            f"  Total Trades:      {stats.get('total_trades', 0)}",
            "",
            "-" * 60,
            f"  Trading Days:      {stats.get('trading_days', 0)}",
            f"  Stop Reason:       {results.get('stop_reason', 'End of period')}",
            "",
            "=" * 60,
        ]
        return "\n".join(lines)
