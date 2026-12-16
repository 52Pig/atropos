"""Compatibility launcher for the CLI in ``src/backtest``."""

from backtest.run import main, run_backtest

__all__ = ["main", "run_backtest"]


if __name__ == "__main__":
    main()
