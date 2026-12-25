"""R-24 Word2Vec recall adapter with independent T-1 trigger baskets."""

from __future__ import annotations

import csv
import hashlib
import math
from datetime import date as DateType, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from market_data.schema import Bar

from .base import Factor


ROUTE_NAME = "r24_word2vec"
ROUTE_VERSION = "0.1.0"
P0_TRIGGERS = (
    "limit_up_close",
    "persistent_strength",
    "abnormal_amount",
    "volume_breakout",
    "theme_internal_strength",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise(symbol: str, vector: np.ndarray) -> np.ndarray | None:
    if vector.ndim != 1 or not np.isfinite(vector).all():
        return None
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        return None
    return vector / norm


def _previous_session(data_source: Any, signal_date: DateType) -> DateType | None:
    days = data_source.get_trading_days(signal_date - timedelta(days=15), signal_date)
    prior = [day for day in days if day < signal_date]
    if prior:
        return prior[-1]
    candidate = signal_date - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def _board_ratio(symbol: str) -> float:
    code = symbol.split(".", 1)[0]
    if code.startswith(("688", "300")):
        return 0.20
    if code.startswith(("4", "8", "92")):
        return 0.30
    return 0.10


class R24Word2Vec(Factor):
    """Generate Word2Vec candidates from an independent T-1 trigger basket."""

    def __init__(
        self,
        vector_path: str,
        trigger_version: str = "limit_up_close",
        candidate_limit: int = 100,
        aggregation: str = "mean",
        name: str = ROUTE_NAME,
    ):
        super().__init__(name)
        if trigger_version not in P0_TRIGGERS:
            raise ValueError(f"Unsupported R-24 P0 trigger: {trigger_version}")
        if candidate_limit <= 0:
            raise ValueError("candidate_limit must be positive")
        if aggregation not in {"mean", "single_seed"}:
            raise ValueError("aggregation must be mean or single_seed")
        self.vector_path = Path(vector_path).resolve()
        self.trigger_version = trigger_version
        self.candidate_limit = candidate_limit
        self.aggregation = aggregation
        self.vectors, self.vector_sha256, self.dimensions = self._load_vectors()
        self.last_diagnostics: dict[str, Any] = {}

    def _load_vectors(self) -> tuple[dict[str, np.ndarray], str, int]:
        if not self.vector_path.is_file():
            raise FileNotFoundError(self.vector_path)
        with self.vector_path.open("r", encoding="utf-8") as stream:
            reader = csv.reader(stream, delimiter="\t")
            header = next(reader, None)
            if not header or len(header) != 2:
                raise ValueError("Word2Vec TSV must start with '<vocabulary>\\t<dimensions>'")
            dimensions = int(header[1])
            vectors: dict[str, np.ndarray] = {}
            for row_number, row in enumerate(reader, start=2):
                if len(row) != 2:
                    raise ValueError(f"Invalid vector row {row_number}")
                symbol, payload = row
                values = np.asarray([float(value) for value in payload.split()], dtype=float)
                if values.size != dimensions or symbol in vectors:
                    raise ValueError(f"Invalid or duplicate vector row {row_number}: {symbol}")
                vector = _normalise(symbol, values)
                if vector is not None:
                    vectors[symbol] = vector
        return vectors, _sha256(self.vector_path), dimensions

    @staticmethod
    def _bars(
        data_source: Any, symbols: list[str], start: DateType, end: DateType
    ) -> dict[str, list[Bar]]:
        return data_source.get_bars(symbols, start, end)

    def _trigger_symbols(
        self, universe: list[str], signal_date: DateType, data_source: Any
    ) -> tuple[list[str], dict[str, Any]]:
        prior = _previous_session(data_source, signal_date)
        if prior is None:
            return [], {"trigger_date": None, "reason": "no_previous_session"}
        history_start = prior - timedelta(days=45)
        bars = self._bars(data_source, universe, history_start, prior)
        rows: dict[str, list[Bar]] = {
            symbol: sorted(items, key=lambda item: item.date) for symbol, items in bars.items()
        }
        valid = {
            symbol: items
            for symbol, items in rows.items()
            if items and items[-1].date == prior and len(items) >= 22
        }
        if self.trigger_version == "limit_up_close":
            selected = self._limit_up(valid, prior, data_source)
        elif self.trigger_version == "persistent_strength":
            selected = self._persistent(valid)
        elif self.trigger_version == "abnormal_amount":
            selected = self._abnormal_amount(valid)
        elif self.trigger_version == "volume_breakout":
            selected = self._volume_breakout(valid)
        else:
            selected = []
        diagnostics = {
            "trigger_date": prior.isoformat(),
            "trigger_count_raw": len(selected),
            "trigger_count_with_vector": sum(symbol in self.vectors for symbol in selected),
            "missing_trigger_symbols": [
                symbol for symbol in selected if symbol not in self.vectors
            ],
        }
        if self.trigger_version == "theme_internal_strength":
            diagnostics.update(
                {
                    "status": "data_blocked",
                    "reason": "PIT theme membership is not exposed by the current DataSource interface",
                }
            )
        return sorted(selected), diagnostics

    def _limit_up(self, rows: dict[str, list[Bar]], prior: DateType, data_source: Any) -> list[str]:
        selected = []
        for symbol, items in rows.items():
            bar = items[-1]
            if data_source.get_is_st(symbol, prior):
                continue
            listing_date = data_source.get_listing_date(symbol)
            if listing_date is not None:
                age = len([item for item in items if item.date >= listing_date])
                if age < 20:
                    continue
            reference = bar.prev_close
            if reference is None and len(items) >= 2:
                reference = items[-2].close
            if reference is None or reference <= 0 or bar.close <= 0:
                continue
            limit_price = reference * (1.0 + _board_ratio(symbol))
            tolerance = max(0.01, abs(limit_price) * 1e-4)
            if abs(bar.close - limit_price) <= tolerance:
                selected.append(symbol)
        return selected

    @staticmethod
    def _persistent(rows: dict[str, list[Bar]]) -> list[str]:
        returns: dict[str, float] = {}
        for symbol, items in rows.items():
            recent = items[-4:]
            if len(recent) < 4 or recent[0].close <= 0:
                continue
            if any(
                item.low <= item.close * (1.0 - _board_ratio(symbol)) + 0.01 for item in recent[-3:]
            ):
                continue
            returns[symbol] = recent[-1].close / recent[0].close - 1.0
        return R24Word2Vec._top_quantile(returns, 0.10)

    @staticmethod
    def _abnormal_amount(rows: dict[str, list[Bar]]) -> list[str]:
        scores = {}
        for symbol, items in rows.items():
            if len(items) < 22 or items[-1].close <= 0 or items[-2].close <= 0:
                continue
            baseline = [item.amount for item in items[-21:-1] if item.amount > 0]
            if len(baseline) < 15:
                continue
            ratio = items[-1].amount / float(np.median(baseline))
            if ratio >= 2.0 and items[-1].close / items[-2].close - 1.0 > 0:
                scores[symbol] = ratio
        return sorted(scores)

    @staticmethod
    def _volume_breakout(rows: dict[str, list[Bar]]) -> list[str]:
        selected = []
        for symbol, items in rows.items():
            if len(items) < 22:
                continue
            baseline_prices = [item.close for item in items[-21:-1] if item.close > 0]
            baseline_amount = [item.amount for item in items[-21:-1] if item.amount > 0]
            if len(baseline_prices) < 15 or len(baseline_amount) < 15:
                continue
            if (
                items[-1].close > max(baseline_prices)
                and items[-1].amount / np.median(baseline_amount) >= 1.5
            ):
                selected.append(symbol)
        return selected

    @staticmethod
    def _top_quantile(values: dict[str, float], quantile: float) -> list[str]:
        if not values:
            return []
        cutoff = float(np.quantile(list(values.values()), 1.0 - quantile, method="higher"))
        return [symbol for symbol, value in values.items() if value >= cutoff]

    def compute(self, universe, date: DateType, data_source) -> dict[str, float]:
        trigger_symbols, diagnostics = self._trigger_symbols(list(universe), date, data_source)
        if diagnostics.get("status") == "data_blocked":
            self.last_diagnostics = diagnostics
            return {}
        valid_triggers = [symbol for symbol in trigger_symbols if symbol in self.vectors]
        diagnostics.update(
            {
                "trigger_version": self.trigger_version,
                "aggregation": self.aggregation,
                "vector_sha256": self.vector_sha256,
                "vector_dimensions": self.dimensions,
                "single_trigger": len(valid_triggers) == 1,
            }
        )
        self.last_diagnostics = diagnostics
        if not valid_triggers:
            return {}
        query_vectors = [self.vectors[symbol] for symbol in valid_triggers]
        candidates = [
            symbol for symbol in universe if symbol in self.vectors and symbol not in valid_triggers
        ]
        if self.aggregation == "single_seed":
            scores = {
                symbol: max(float(np.dot(self.vectors[symbol], vector)) for vector in query_vectors)
                for symbol in candidates
            }
        else:
            query = np.sum(query_vectors, axis=0)
            norm = float(np.linalg.norm(query))
            if norm <= 0 or not math.isfinite(norm):
                self.last_diagnostics["reason"] = "zero_norm_query"
                return {}
            query /= norm
            scores = {symbol: float(np.dot(query, self.vectors[symbol])) for symbol in candidates}
        ordered = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))[
            : self.candidate_limit
        ]
        self.last_diagnostics["candidate_count"] = len(ordered)
        return {symbol: scores[symbol] for symbol in ordered}


def create_factor(params: dict, name: str) -> Factor:
    return R24Word2Vec(name=name, **params)
