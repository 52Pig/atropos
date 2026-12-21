"""OLS price-response recall using point-in-time minute bars."""

from __future__ import annotations

from collections import deque
from datetime import date
import json
import math
from pathlib import Path

import numpy as np

from backtest.recall_pipeline.intraday_price_elasticity_audit import (
    HISTORY_DAYS,
    MIN_HISTORY,
    MIN_OBSERVATIONS,
    VAR_FLOOR,
    _ols_slope,
    _parse_rows,
    _partition_date,
)
from .base import Factor


def _historical_amount_medians(history_values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(history_values) & (history_values > 0)
    eligible_slots = valid.sum(axis=0) >= MIN_HISTORY
    medians = np.full(history_values.shape[1], np.nan)
    if eligible_slots.any():
        positive_values = np.where(
            valid[:, eligible_slots], history_values[:, eligible_slots], np.nan
        )
        medians[eligible_slots] = np.nanmedian(positive_values, axis=0)
    return medians


class IntradayPriceElasticityOLS(Factor):
    """Rank stocks by positive minute OLS slope against their T-1 baseline."""

    def __init__(self, minute_data_root: str, name: str):
        super().__init__(name)
        self.minute_data_root = Path(minute_data_root).expanduser().resolve()
        if not self.minute_data_root.is_dir():
            raise FileNotFoundError(
                f"PIT minute data directory does not exist: {self.minute_data_root}"
            )
        self.partition_paths = sorted(
            path
            for year in self.minute_data_root.iterdir()
            if year.is_dir() and year.name.isdigit()
            for path in year.glob("hs_quant_base_*.json")
        )
        self.partition_dates = [_partition_date(path) for path in self.partition_paths]
        if not self.partition_paths or self.partition_dates != sorted(set(self.partition_dates)):
            raise ValueError("PIT minute partitions must have unique, sorted dates")
        self.date_positions = {day: index for index, day in enumerate(self.partition_dates)}
        self.history: dict[str, deque[np.ndarray]] = {}
        self.last_seen: dict[str, int] = {}
        self.last_processed_position: int | None = None

    def compute(self, universe: list[str], date: date, data_source) -> dict[str, float]:
        position = self.date_positions.get(date)
        if position is None:
            raise ValueError(f"No PIT minute partition for signal date {date}")
        if self.last_processed_position is not None and position <= self.last_processed_position:
            raise ValueError("R-18 OLS dates must be evaluated in chronological order")

        scores: dict[str, float] = {}
        first_position = max(0, position - HISTORY_DAYS)
        if self.last_processed_position is None:
            preceding = range(first_position, position)
        else:
            preceding = range(self.last_processed_position + 1, position)
        for prior_position in preceding:
            self._process_partition(prior_position, set(), None)

        self._process_partition(position, set(universe), scores)
        self.last_processed_position = position
        return scores

    def preprocess(self, values: dict[str, float]) -> dict[str, float]:
        return {
            symbol: score for symbol, score in values.items() if math.isfinite(score) and score > 0
        }

    def _process_partition(self, position: int, universe: set[str], scores: dict | None) -> None:
        trade_day = self.partition_dates[position]
        path = self.partition_paths[position]
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                records = json.loads(line)
                if not isinstance(records, dict):
                    raise ValueError(f"Expected a stock object in PIT partition {path}")
                for symbol, record in records.items():
                    if len(symbol) != 6 or not symbol.isdigit():
                        continue
                    parsed = _parse_rows(record, trade_day)
                    history = self.history.setdefault(symbol, deque(maxlen=HISTORY_DAYS))
                    previous_position = self.last_seen.get(symbol)
                    if previous_position is not None:
                        missing_days = min(position - previous_position - 1, HISTORY_DAYS)
                        for _ in range(max(0, missing_days)):
                            history.append(np.full(236, np.nan))

                    if (
                        scores is not None
                        and symbol in universe
                        and not parsed["duplicate_any"]
                        and len(history) == HISTORY_DAYS
                    ):
                        history_values = np.stack(tuple(history))
                        medians = _historical_amount_medians(history_values)
                        valid = parsed["valid"] & np.isfinite(medians) & (medians > 0)
                        slots = np.flatnonzero(valid)
                        if len(slots) >= MIN_OBSERVATIONS:
                            x = np.log(parsed["amounts"][slots] / medians[slots])
                            returns = parsed["returns"][slots]
                            if float(np.var(x)) > VAR_FLOOR and float(np.std(returns, ddof=1)) > 0:
                                score = _ols_slope(x, returns)
                                if score is not None and score > 0:
                                    scores[symbol] = score

                    history.append(
                        parsed["amounts"].copy()
                        if not parsed["duplicate_any"]
                        else np.full(236, np.nan)
                    )
                    self.last_seen[symbol] = position


def create_factor(params: dict, name: str) -> Factor:
    minute_data_root = params.get("minute_data_root")
    if not isinstance(minute_data_root, str) or not minute_data_root.strip():
        raise ValueError("minute_data_root is required for R-18 OLS")
    return IntradayPriceElasticityOLS(minute_data_root=minute_data_root, name=name)
