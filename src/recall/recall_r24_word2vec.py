"""R-24 Word2Vec recall adapter with independent T-1 trigger baskets."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import date as DateType, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np

from market_data.schema import Bar

from .base import Factor


ROUTE_NAME = "r24_word2vec"
ROUTE_VERSION = "0.1.0"
P0_TRIGGERS = (
    "limit_up_close",
    "leader_event",
    "leader_event_global",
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
    return prior[-1] if prior else None


def _board_ratio(symbol: str) -> float:
    code = symbol.split(".", 1)[0]
    if code.startswith(("688", "300")):
        return 0.20
    if code.startswith(("4", "8", "92")):
        return 0.30
    return 0.10


def _limit_price(reference: float, symbol: str, direction: int) -> float:
    """Rebuild a 0.01-tick limit price from the unadjusted previous close."""
    raw = Decimal(str(reference)) * (
        Decimal("1") + Decimal(str(direction)) * Decimal(str(_board_ratio(symbol)))
    )
    return float(raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _adjusted_close(bar: Bar) -> float | None:
    value = float(bar.adjusted_close())
    if not math.isfinite(value) or value <= 0:
        return None
    return value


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
        if aggregation not in {"mean", "single_seed", "consensus"}:
            raise ValueError("aggregation must be mean, single_seed, or consensus")
        self.vector_path = Path(vector_path).resolve()
        self.trigger_version = trigger_version
        self.candidate_limit = candidate_limit
        self.aggregation = aggregation
        self.vectors, self.vector_sha256, self.dimensions = self._load_vectors()
        self.vocabulary_path = self.vector_path.with_name("vocabulary.json")
        self.release_manifest_path = self.vector_path.with_name("release_manifest.json")
        self.vocabulary_sha256, self.release_manifest_sha256, self.model_version = (
            self._validate_release_inputs()
        )
        self.code_vectors = {
            symbol.split(".", 1)[0]: vector for symbol, vector in self.vectors.items()
        }
        self._bar_cache: dict[str, list[Bar]] = {}
        self._bar_cache_loaded = False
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

    def _validate_release_inputs(self) -> tuple[str, str, str]:
        if not self.vocabulary_path.is_file() or not self.release_manifest_path.is_file():
            raise FileNotFoundError(
                "Word2Vec vocabulary.json and release_manifest.json are required"
            )
        vocabulary = json.loads(self.vocabulary_path.read_text(encoding="utf-8"))
        if isinstance(vocabulary, dict):
            vocabulary = vocabulary.get("vocabulary", vocabulary.get("tokens", []))
        if not isinstance(vocabulary, list) or set(vocabulary) != set(self.vectors):
            raise ValueError("vocabulary.json does not match stock_vectors.tsv")
        manifest = json.loads(self.release_manifest_path.read_text(encoding="utf-8"))
        model_version = str(manifest.get("model_version", "")).strip()
        if not model_version:
            raise ValueError("release_manifest.json must contain model_version")
        if manifest.get("dimensions") is not None and manifest.get("dimensions") != self.dimensions:
            raise ValueError("release_manifest.json dimensions do not match stock_vectors.tsv")
        training_start = manifest.get("training_start") or manifest.get("train_start")
        training_end = manifest.get("training_end") or manifest.get("train_end")
        warnings = []
        if not training_start or not training_end:
            warnings.append("release_manifest_training_range_missing")
        if not str(manifest.get("dataset_fingerprint", "")).strip():
            warnings.append("release_manifest_dataset_fingerprint_missing")
        status = str(manifest.get("release_status", manifest.get("status", ""))).strip().lower()
        if status not in {"accepted", "approved"}:
            warnings.append("release_manifest_release_status_not_approved")
        self.release_warnings = warnings
        return (
            _sha256(self.vocabulary_path),
            _sha256(self.release_manifest_path),
            model_version,
        )

    def input_manifest(self) -> dict[str, Any]:
        return {
            "route_name": ROUTE_NAME,
            "route_version": ROUTE_VERSION,
            "trigger_version": self.trigger_version,
            "aggregation": self.aggregation,
            "candidate_limit": self.candidate_limit,
            "vector_model_version": self.model_version,
            "vector_dimensions": self.dimensions,
            "vector_sha256": self.vector_sha256,
            "vocabulary_sha256": self.vocabulary_sha256,
            "release_manifest_sha256": self.release_manifest_sha256,
            "trigger_asof": "T-1 close",
            "window_start_rule": "T-21",
            "window_end_rule": "T-2",
            "release_warnings": list(self.release_warnings),
            "vector_normalization": "l2_each_then_l2_mean",
            "single_trigger_policy": "allow_and_mark_single_trigger",
        }

    def _vector_for_symbol(self, symbol: str) -> np.ndarray | None:
        vector = self.vectors.get(symbol)
        return vector if vector is not None else self.code_vectors.get(symbol.split(".", 1)[0])

    @staticmethod
    def _bars(
        data_source: Any, symbols: list[str], start: DateType, end: DateType
    ) -> dict[str, list[Bar]]:
        return data_source.get_bars(symbols, start, end)

    def _ensure_bar_cache(
        self, universe: list[str], signal_date: DateType, data_source: Any
    ) -> None:
        if self._bar_cache_loaded:
            return
        start = (
            DateType(2020, 1, 1) if signal_date.year <= 2025 else signal_date - timedelta(days=1200)
        )
        end = DateType(2025, 12, 31) if signal_date.year <= 2025 else signal_date
        loaded = self._bars(data_source, universe, start, end)
        self._bar_cache = {
            symbol: sorted(items, key=lambda item: item.date) for symbol, items in loaded.items()
        }
        self._bar_cache_loaded = True

    def _panel_limit_up(
        self, universe: list[str], prior: DateType, data_source: Any
    ) -> tuple[list[str], dict[str, Any]] | None:
        source = data_source
        while hasattr(source, "_source"):
            source = source._source
        if not hasattr(source, "_panel") or not hasattr(source, "_date_index"):
            return None
        prior_index = source._date_index.get(prior)
        if prior_index is None or prior_index < 20:
            return None
        indices = [source._symbol_index.get(symbol) for symbol in universe]
        valid_positions = [index for index, value in enumerate(indices) if value is not None]
        if not valid_positions:
            return [], {"trigger_date": prior.isoformat(), "rejection_reasons": {}}
        symbol_indices = np.asarray([indices[index] for index in valid_positions], dtype=int)
        symbols = [universe[index] for index in valid_positions]
        window = np.asarray(source._panel[prior_index - 20 : prior_index + 1, symbol_indices, :])
        complete = np.isfinite(window[:, :, 3]).all(axis=0)
        active = np.isfinite(window[-1, :, 3]) & (window[-1, :, 4] > 0)
        previous_close = window[-1, :, 7]
        previous_close = np.where(np.isfinite(previous_close), previous_close, window[-2, :, 3])
        ratios = np.asarray([_board_ratio(symbol) for symbol in symbols])
        rebuilt = np.floor(previous_close * (1.0 + ratios) * 100.0 + 0.5) / 100.0
        selected = []
        rejection_reasons = {}
        for position, symbol in enumerate(symbols):
            if not complete[position]:
                rejection_reasons[symbol] = "missing_or_extra_trading_session"
                continue
            if not active[position]:
                rejection_reasons[symbol] = "suspended_on_trigger_date"
                continue
            if data_source.get_is_st(symbol, prior):
                rejection_reasons[symbol] = "st_on_trigger_date"
                continue
            if (
                math.isfinite(float(previous_close[position]))
                and window[-1, position, 3] == rebuilt[position]
            ):
                selected.append(symbol)
        return sorted(selected), {
            "trigger_date": prior.isoformat(),
            "trigger_count_raw": len(selected),
            "trigger_count_with_vector": sum(
                self._vector_for_symbol(symbol) is not None for symbol in selected
            ),
            "missing_trigger_symbols": [
                symbol for symbol in selected if self._vector_for_symbol(symbol) is None
            ],
            "rejection_reasons": rejection_reasons,
            "optimized_path": "memory_panel_vectorized",
        }

    def _trigger_symbols(
        self, universe: list[str], signal_date: DateType, data_source: Any
    ) -> tuple[list[str], dict[str, Any]]:
        prior = _previous_session(data_source, signal_date)
        if prior is None:
            return [], {"trigger_date": None, "reason": "no_previous_session"}
        calendar = [
            day
            for day in data_source.get_trading_days(prior - timedelta(days=60), prior)
            if day <= prior
        ]
        expected_sessions = calendar[-21:]
        if len(expected_sessions) != 21 or expected_sessions[-1] != prior:
            return [], {
                "trigger_date": prior.isoformat(),
                "reason": "incomplete_pit_trading_calendar",
                "expected_session_count": len(expected_sessions),
            }
        if self.trigger_version == "limit_up_close":
            optimized = self._panel_limit_up(universe, prior, data_source)
            if optimized is not None:
                return optimized
        history_start = expected_sessions[0]
        self._ensure_bar_cache(universe, signal_date, data_source)
        bars = {
            symbol: [
                bar for bar in self._bar_cache.get(symbol, []) if history_start <= bar.date <= prior
            ]
            for symbol in universe
        }
        rows: dict[str, list[Bar]] = {
            symbol: sorted(items, key=lambda item: item.date) for symbol, items in bars.items()
        }
        valid = {}
        rejection_reasons: dict[str, str] = {}
        expected_set = set(expected_sessions)
        for symbol in universe:
            items = rows.get(symbol, [])
            item_dates = {item.date for item in items}
            if item_dates != expected_set:
                rejection_reasons[symbol] = "missing_or_extra_trading_session"
                continue
            if any(data_source.get_is_suspended(symbol, day) for day in expected_sessions):
                rejection_reasons[symbol] = "suspended_in_trigger_window"
                continue
            listing_date = data_source.get_listing_date(symbol)
            if listing_date is not None and listing_date > expected_sessions[0]:
                rejection_reasons[symbol] = "listed_after_window_start"
                continue
            delisting_date = data_source.get_delisting_date(symbol)
            if delisting_date is not None and delisting_date <= prior:
                rejection_reasons[symbol] = "delisted_on_or_before_trigger_date"
                continue
            if getattr(data_source, "get_is_resumption", lambda *_: False)(symbol, prior):
                rejection_reasons[symbol] = "resumption_on_trigger_date"
                continue
            valid[symbol] = items
        if self.trigger_version == "limit_up_close":
            selected = self._limit_up(valid, prior, data_source)
        elif self.trigger_version == "leader_event":
            selected = self._leader_event(valid, prior, data_source, require_sector=True)
        elif self.trigger_version == "leader_event_global":
            selected = self._leader_event(valid, prior, data_source, require_sector=False)
        elif self.trigger_version == "persistent_strength":
            selected = self._persistent(valid, prior, data_source)
        elif self.trigger_version == "abnormal_amount":
            selected = self._abnormal_amount(valid)
        elif self.trigger_version == "volume_breakout":
            selected = self._volume_breakout(valid)
        else:
            selected = []
        diagnostics = {
            "trigger_date": prior.isoformat(),
            "trigger_count_raw": len(selected),
            "trigger_count_with_vector": sum(
                self._vector_for_symbol(symbol) is not None for symbol in selected
            ),
            "missing_trigger_symbols": [
                symbol for symbol in selected if self._vector_for_symbol(symbol) is None
            ],
            "rejection_reasons": rejection_reasons,
        }
        if self.trigger_version == "theme_internal_strength":
            diagnostics.update(
                {
                    "status": "data_blocked",
                    "reason": "PIT theme membership is not exposed by the current DataSource interface",
                }
            )
        return sorted(selected), diagnostics

    def _leader_event(
        self,
        rows: dict[str, list[Bar]],
        prior: DateType,
        data_source: Any,
        *,
        require_sector: bool,
    ) -> list[str]:
        """Select a small, quality-filtered T-1 limit-up seed basket."""
        records = {}
        for symbol, items in rows.items():
            if len(items) < 21 or data_source.get_is_st(symbol, prior):
                continue
            current = items[-1]
            reference = current.prev_close or items[-2].close
            if reference <= 0 or current.close != _limit_price(reference, symbol, 1):
                continue
            baseline_amount = [item.amount for item in items[-21:-1] if item.amount > 0]
            if len(baseline_amount) < 15:
                continue
            amount_ratio = current.amount / float(np.median(baseline_amount))
            if amount_ratio < 1.5:
                continue
            recent = [_adjusted_close(item) for item in items[-4:]]
            if any(value is None for value in recent) or recent[0] <= 0:
                continue
            three_day_return = recent[-1] / recent[0] - 1.0
            if three_day_return <= 0:
                continue
            limit_count = sum(
                item.close == _limit_price(item.prev_close or items[index - 1].close, symbol, 1)
                for index, item in enumerate(items[-21:], start=len(items) - 21)
                if index > 0 and (item.prev_close or items[index - 1].close) > 0
            )
            if limit_count > 2:
                continue
            sector = data_source.get_sector(symbol, prior) if require_sector else "_global"
            if require_sector and not sector:
                continue
            records[symbol] = (sector, amount_ratio, three_day_return)
        by_sector: dict[str, list[tuple[str, float, float]]] = {}
        for symbol, (sector, amount_ratio, ret) in records.items():
            by_sector.setdefault(sector, []).append((symbol, amount_ratio, ret))
        ranked = []
        for members in by_sector.values():
            if len(members) < 5:
                continue
            ret_cut = np.quantile([item[2] for item in members], 0.8, method="higher")
            amount_cut = np.quantile([item[1] for item in members], 0.8, method="higher")
            for symbol, amount_ratio, ret in members:
                if ret >= ret_cut and amount_ratio >= amount_cut:
                    ranked.append((amount_ratio + ret, symbol))
        return [symbol for _, symbol in sorted(ranked, reverse=True)[:20]]

    def _limit_up(self, rows: dict[str, list[Bar]], prior: DateType, data_source: Any) -> list[str]:
        selected = []
        for symbol, items in rows.items():
            bar = items[-1]
            if data_source.get_is_st(symbol, prior):
                continue
            listing_date = data_source.get_listing_date(symbol)
            if listing_date is not None:
                age = len([item for item in items if item.date >= listing_date])
                if age <= 20:
                    continue
            if getattr(data_source, "get_is_resumption", lambda *_: False)(symbol, prior):
                continue
            reference = bar.prev_close
            if reference is None and len(items) >= 2:
                reference = items[-2].close
            if reference is None or reference <= 0 or bar.close <= 0:
                continue
            limit_price = _limit_price(reference, symbol, 1)
            if bar.close == limit_price:
                selected.append(symbol)
        return selected

    @staticmethod
    def _persistent(rows: dict[str, list[Bar]], prior: DateType, data_source: Any) -> list[str]:
        returns: dict[str, float] = {}
        for symbol, items in rows.items():
            recent = items[-4:]
            start_price = _adjusted_close(recent[0]) if len(recent) >= 4 else None
            end_price = _adjusted_close(recent[-1]) if len(recent) >= 4 else None
            if start_price is None or end_price is None:
                continue
            if any(data_source.get_is_st(symbol, item.date) for item in recent[-3:]):
                continue
            down_limit = False
            for index, item in enumerate(recent[-3:], start=len(recent) - 3):
                reference = item.prev_close or recent[index - 1].close
                if reference > 0 and item.low <= _limit_price(reference, symbol, -1):
                    down_limit = True
                    break
            if down_limit:
                continue
            returns[symbol] = end_price / start_price - 1.0
        return R24Word2Vec._top_quantile(returns, 0.10)

    @staticmethod
    def _abnormal_amount(rows: dict[str, list[Bar]]) -> list[str]:
        scores = {}
        for symbol, items in rows.items():
            current_price = _adjusted_close(items[-1])
            previous_price = _adjusted_close(items[-2]) if len(items) >= 2 else None
            if len(items) < 22 or current_price is None or previous_price is None:
                continue
            baseline = [item.amount for item in items[-21:-1] if item.amount > 0]
            if len(baseline) < 15:
                continue
            ratio = items[-1].amount / float(np.median(baseline))
            if ratio >= 2.0 and current_price / previous_price - 1.0 > 0:
                scores[symbol] = ratio
        return sorted(scores)

    @staticmethod
    def _volume_breakout(rows: dict[str, list[Bar]]) -> list[str]:
        selected = []
        for symbol, items in rows.items():
            if len(items) < 22:
                continue
            baseline_prices = [
                price for item in items[-21:-1] if (price := _adjusted_close(item)) is not None
            ]
            baseline_amount = [item.amount for item in items[-21:-1] if item.amount > 0]
            current_price = _adjusted_close(items[-1])
            if len(baseline_prices) < 15 or len(baseline_amount) < 15 or current_price is None:
                continue
            if (
                current_price > max(baseline_prices)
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
        valid_triggers = [
            symbol for symbol in trigger_symbols if self._vector_for_symbol(symbol) is not None
        ]
        diagnostics.update(
            {
                "trigger_version": self.trigger_version,
                "aggregation": self.aggregation,
                "vector_sha256": self.vector_sha256,
                "vector_dimensions": self.dimensions,
                "vector_model_version": self.model_version,
                "single_trigger": len(valid_triggers) == 1,
            }
        )
        self.last_diagnostics = diagnostics
        if not valid_triggers:
            return {}
        query_vectors = [self._vector_for_symbol(symbol) for symbol in valid_triggers]
        candidates = []
        rejected_candidates: dict[str, str] = {}
        for symbol in universe:
            if self._vector_for_symbol(symbol) is None or symbol in valid_triggers:
                continue
            if data_source.get_is_suspended(symbol, date):
                rejected_candidates[symbol] = "suspended_on_signal_date"
                continue
            listing_date = data_source.get_listing_date(symbol)
            if listing_date is not None and listing_date > date:
                rejected_candidates[symbol] = "listed_after_signal_date"
                continue
            delisting_date = data_source.get_delisting_date(symbol)
            if delisting_date is not None and delisting_date <= date:
                rejected_candidates[symbol] = "delisted_on_or_before_signal_date"
                continue
            candidates.append(symbol)
        self.last_diagnostics["candidate_rejection_reasons"] = rejected_candidates
        if self.aggregation == "single_seed":
            scores = {
                symbol: max(
                    float(np.dot(self._vector_for_symbol(symbol), vector))
                    for vector in query_vectors
                )
                for symbol in candidates
            }
        elif self.aggregation == "consensus":
            scores = {
                symbol: sum(
                    float(np.dot(self._vector_for_symbol(symbol), vector) >= 0.55)
                    for vector in query_vectors
                )
                for symbol in candidates
            }
            ordered = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))
            scores = {
                symbol: float(
                    max(np.dot(self._vector_for_symbol(symbol), vector) for vector in query_vectors)
                )
                for symbol in ordered
                if scores[symbol] >= 2
            }
        else:
            query = np.sum(query_vectors, axis=0)
            norm = float(np.linalg.norm(query))
            if norm <= 0 or not math.isfinite(norm):
                self.last_diagnostics["reason"] = "zero_norm_query"
                return {}
            query /= norm
            scores = {
                symbol: float(np.dot(query, self._vector_for_symbol(symbol)))
                for symbol in candidates
            }
        ordered = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))[
            : self.candidate_limit
        ]
        self.last_diagnostics["candidate_count"] = len(ordered)
        return {symbol: scores[symbol] for symbol in ordered}


def create_factor(params: dict, name: str) -> Factor:
    return R24Word2Vec(name=name, **params)
