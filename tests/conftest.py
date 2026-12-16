"""Shared test fixtures for Atropos."""

import csv
import os
import tempfile
from datetime import date as DateType, timedelta

import pytest


@pytest.fixture
def temp_data_dir():
    """Create a temporary directory with mock CSV data for 10 symbols."""
    tmp = tempfile.mkdtemp()
    symbols = [f"{i:06d}" for i in range(1, 11)]
    base_date = DateType(2023, 1, 1)
    days = 260

    for sym in symbols:
        path = os.path.join(tmp, f"{sym}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["date", "open", "high", "low", "close", "volume", "amount", "adj_factor"]
            )
            price = 10.0 + int(sym) % 90  # stable, distinct starting price per symbol
            for i in range(days):
                d = base_date + timedelta(days=i)
                if d.weekday() >= 5:
                    continue  # skip weekends
                # Random walk with drift
                import random

                random.seed(f"{sym}{d}")
                rtn = random.gauss(0.0005, 0.02)
                price = price * (1 + rtn)
                if price <= 0:
                    price = 1.0
                open_p = price * (1 + random.gauss(0, 0.005))
                high_p = max(open_p, price) * (1 + abs(random.gauss(0, 0.01)))
                low_p = min(open_p, price) * (1 - abs(random.gauss(0, 0.01)))
                close_p = price
                vol = int(abs(random.gauss(5000000, 2000000)))
                amount = close_p * vol
                writer.writerow(
                    [
                        d.isoformat(),
                        round(open_p, 2),
                        round(high_p, 2),
                        round(low_p, 2),
                        round(close_p, 2),
                        vol,
                        round(amount, 2),
                        1.0,
                    ]
                )

    yield tmp

    # Cleanup
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def sample_calendar():
    from utils.calendar import AShareCalendar

    return AShareCalendar()


@pytest.fixture
def basic_config(temp_data_dir):
    from backtest.config import BacktestConfig

    return BacktestConfig(
        start_date=DateType(2023, 1, 3),
        end_date=DateType(2023, 12, 29),
        initial_cash=1_000_000.0,
        data_root=temp_data_dir,
        generate_report=False,
        generate_plots=False,
    )
