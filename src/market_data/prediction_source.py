"""PredictionDataSource: loads pre-computed model predictions from CSV.

Wraps the output of Hephaestus-Forge's generate_all_predictions.py.
The CSV has columns: stock_code, date, composite_score, pred_<target_name>...

Provides alpha vectors (composite_score per symbol per date) for
ModelBasedStrategy and integrates with the Atropos DataSource interface
for price lookups.
"""

import csv
import logging
import math
from collections import defaultdict
from datetime import date as DateType, datetime
from typing import Optional

from .source import DataSource

logger = logging.getLogger(__name__)


class PredictionDataSource:
    """Loads model predictions from a pre-computed CSV file.

    The CSV format (from Hephaestus-Forge generate_all_predictions.py):
        stock_code,date,composite_score,pred_next_1d_buy_timing,...

    Example:
        source = PredictionDataSource("all_predictions.csv")
        alpha = source.get_alpha_vector(["000001.SZ", "000002.SZ"], date(2026, 1, 6))
        top50 = source.get_top_stocks(date(2026, 1, 6), top_k=50)
    """

    def __init__(
        self,
        csv_path: str,
        bar_data_source: Optional[DataSource] = None,
        encoding: str = "utf-8-sig",
        date_format: str = "%Y%m%d",
        timing_mode: str = "legacy_previous_session",
        strict_timing: Optional[bool] = None,
        allow_timing_assumptions: bool = False,
    ):
        self._csv_path = csv_path
        self._bar_source = bar_data_source
        self._encoding = encoding
        self._date_format = date_format
        if timing_mode not in {"after_close", "before_open", "legacy_previous_session"}:
            raise ValueError(
                "timing_mode must be after_close, before_open, or legacy_previous_session"
            )
        self.timing_mode = timing_mode
        # A non-legacy run must prove when a row became usable.  Legacy files
        # remain readable for historical comparisons, but they are never
        # silently upgraded to an audited timing contract.
        self.strict_timing = (
            (timing_mode != "legacy_previous_session")
            if strict_timing is None
            else bool(strict_timing)
        )
        self.allow_timing_assumptions = bool(allow_timing_assumptions)

        # Internal: {date -> {stock_code -> {composite_score, pred_*, ...}}}
        self._predictions: dict[DateType, dict[str, dict]] = defaultdict(dict)
        self._all_dates: list[DateType] = []
        self._all_stocks: set[str] = set()
        self._target_columns: list[str] = []
        self._loaded = False
        self._load_errors: list[str] = []
        self._load_error_count = 0
        self._timing_rows_explicit = 0
        self._timing_rows_assumed = 0
        self._timing_contract_counts: dict[str, int] = {}
        self._duplicate_row_count = 0

    def load(self) -> "PredictionDataSource":
        """Load the CSV into memory. Returns self for chaining."""
        logger.info(f"Loading predictions from {self._csv_path}")
        self._loaded = False
        self._predictions.clear()
        self._all_stocks.clear()
        self._all_dates.clear()
        self._target_columns.clear()
        self._load_errors.clear()
        self._load_error_count = 0
        self._timing_rows_explicit = 0
        self._timing_rows_assumed = 0
        self._timing_contract_counts.clear()
        self._duplicate_row_count = 0
        seen_rows: set[tuple[DateType, str]] = set()
        with open(self._csv_path, "r", encoding=self._encoding) as f:
            reader = csv.DictReader(f)
            fields = {str(name).strip().lower(): name for name in (reader.fieldnames or [])}
            feature_cutoff_col = next(
                (
                    fields[k]
                    for k in ("feature_cutoff_date", "feature_date", "as_of_date")
                    if k in fields
                ),
                None,
            )
            available_col = next(
                (
                    fields[k]
                    for k in ("prediction_available_date", "available_date", "prediction_date")
                    if k in fields
                ),
                None,
            )
            earliest_fill_col = next(
                (
                    fields[k]
                    for k in ("earliest_fill_date", "earliest_execution_date")
                    if k in fields
                ),
                None,
            )
            feature_cutoff_ts_col = next(
                (
                    fields[k]
                    for k in ("feature_cutoff_timestamp", "feature_cutoff_time")
                    if k in fields
                ),
                None,
            )
            prediction_ts_col = next(
                (fields[k] for k in ("prediction_timestamp", "prediction_time") if k in fields),
                None,
            )
            earliest_fill_ts_col = next(
                (
                    fields[k]
                    for k in ("earliest_fill_timestamp", "earliest_execution_timestamp")
                    if k in fields
                ),
                None,
            )
            timing_col = next(
                (fields[k] for k in ("timing_contract", "timing_mode") if k in fields), None
            )
            if self.strict_timing:
                required = {
                    "feature_cutoff_date": feature_cutoff_col,
                    "prediction_available_date": available_col,
                    "feature_cutoff_timestamp": feature_cutoff_ts_col,
                    "prediction_timestamp": prediction_ts_col,
                    "timing_contract": timing_col,
                }
                missing = [name for name, column in required.items() if column is None]
                if missing:
                    raise ValueError(
                        f"Prediction file {self._csv_path} lacks timing columns required for "
                        f"prediction_timing_mode={self.timing_mode}: {', '.join(missing)}"
                    )
            # Detect target columns
            for col in reader.fieldnames or []:
                if col.startswith("pred_"):
                    self._target_columns.append(col)

            for line_number, row in enumerate(reader, start=2):
                try:
                    stock = row["stock_code"].strip()
                    date_str = row["date"].strip()
                    score = float(row.get("composite_score", ""))
                    if not math.isfinite(score):
                        raise ValueError("missing or non-finite composite_score")

                    d = self._parse_date(date_str)
                    if d is None:
                        raise ValueError("invalid prediction date")

                    # A symbol/date pair is the primary key of a prediction
                    # table.  Silently letting the last CSV row win makes a
                    # run depend on file ordering and breaks reproducibility.
                    row_key = (d, stock)
                    if row_key in seen_rows:
                        self._duplicate_row_count += 1
                        raise ValueError(f"duplicate prediction row for {stock} on {d.isoformat()}")
                    seen_rows.add(row_key)

                    feature_cutoff_text = (
                        row.get(feature_cutoff_col, "") if feature_cutoff_col else ""
                    )
                    available_text = row.get(available_col, "") if available_col else ""
                    feature_cutoff = (
                        self._parse_date(feature_cutoff_text) if feature_cutoff_col else d
                    )
                    available_date = self._parse_date(available_text) if available_col else d
                    earliest_fill = (
                        self._parse_date(row.get(earliest_fill_col, ""))
                        if earliest_fill_col
                        else None
                    )
                    feature_cutoff_timestamp = (
                        self._parse_datetime(row.get(feature_cutoff_ts_col, ""))
                        if feature_cutoff_ts_col
                        else None
                    )
                    prediction_timestamp = (
                        self._parse_datetime(row.get(prediction_ts_col, ""))
                        if prediction_ts_col
                        else None
                    )
                    earliest_fill_timestamp = (
                        self._parse_datetime(row.get(earliest_fill_ts_col, ""))
                        if earliest_fill_ts_col
                        else None
                    )
                    row_timing = (row.get(timing_col, "") or "").strip() if timing_col else ""
                    if self.strict_timing:
                        if not str(feature_cutoff_text).strip() or feature_cutoff is None:
                            raise ValueError("missing or invalid feature_cutoff_date")
                        if not str(available_text).strip() or available_date is None:
                            raise ValueError("missing or invalid prediction_available_date")
                        if (
                            not str(row.get(feature_cutoff_ts_col, "")).strip()
                            or feature_cutoff_timestamp is None
                        ):
                            raise ValueError("missing or invalid feature_cutoff_timestamp")
                        if (
                            not str(row.get(prediction_ts_col, "")).strip()
                            or prediction_timestamp is None
                        ):
                            raise ValueError("missing or invalid prediction_timestamp")
                        if not row_timing:
                            raise ValueError("missing timing_contract")
                        expected_prefix = {
                            "after_close": "after_close",
                            "before_open": "before_open",
                        }[self.timing_mode]
                        if not row_timing.lower().startswith(expected_prefix):
                            raise ValueError(
                                f"timing_contract={row_timing!r} does not match "
                                f"prediction_timing_mode={self.timing_mode}"
                            )
                        if (
                            "assumed_from_legacy" in row_timing.lower()
                            and not self.allow_timing_assumptions
                        ):
                            raise ValueError(
                                "timing_contract is marked as assumed_from_legacy; "
                                "regenerate predictions with the real inference pipeline or explicitly "
                                "set allow_timing_assumptions=true for a diagnostic run"
                            )
                    if feature_cutoff is not None and feature_cutoff > d:
                        raise ValueError("feature_cutoff_date is after prediction date")
                    if available_date is not None and available_date < feature_cutoff:
                        raise ValueError("prediction_available_date is before feature cutoff")
                    if earliest_fill is not None and earliest_fill < available_date:
                        raise ValueError("earliest_fill_date is before prediction availability")
                    if (
                        self.strict_timing
                        and earliest_fill is not None
                        and self.timing_mode == "after_close"
                        and earliest_fill <= d
                    ):
                        raise ValueError(
                            "after_close prediction cannot be filled on or before its prediction date"
                        )
                    if (
                        prediction_timestamp is not None
                        and feature_cutoff_timestamp is not None
                        and prediction_timestamp < feature_cutoff_timestamp
                    ):
                        raise ValueError("prediction_timestamp is before feature_cutoff_timestamp")
                    if (
                        earliest_fill_timestamp is not None
                        and prediction_timestamp is not None
                        and earliest_fill_timestamp < prediction_timestamp
                    ):
                        raise ValueError("earliest_fill_timestamp is before prediction_timestamp")
                    if (
                        earliest_fill is not None
                        and earliest_fill_timestamp is not None
                        and earliest_fill != earliest_fill_timestamp.date()
                    ):
                        raise ValueError(
                            "earliest_fill_date disagrees with earliest_fill_timestamp"
                        )
                    if (
                        feature_cutoff_timestamp is not None
                        and feature_cutoff != feature_cutoff_timestamp.date()
                    ):
                        raise ValueError(
                            "feature_cutoff_date disagrees with feature_cutoff_timestamp"
                        )
                    if (
                        prediction_timestamp is not None
                        and available_date is not None
                        and prediction_timestamp.date() < available_date
                    ):
                        raise ValueError("prediction_timestamp is before prediction_available_date")
                    if (
                        self.strict_timing
                        and prediction_timestamp is not None
                        and available_date is not None
                        and prediction_timestamp.date() != available_date
                    ):
                        raise ValueError(
                            "prediction_timestamp date disagrees with prediction_available_date"
                        )
                    if self.strict_timing:
                        earliest_date_present = earliest_fill is not None
                        earliest_timestamp_present = earliest_fill_timestamp is not None
                        if earliest_date_present != earliest_timestamp_present:
                            raise ValueError(
                                "earliest_fill_date and earliest_fill_timestamp must be supplied together"
                            )
                    pred_dict = {
                        "composite_score": score,
                        "feature_cutoff_date": feature_cutoff or d,
                        "prediction_available_date": available_date or d,
                        "earliest_fill_date": earliest_fill,
                        "feature_cutoff_timestamp": feature_cutoff_timestamp,
                        "prediction_timestamp": prediction_timestamp,
                        "earliest_fill_timestamp": earliest_fill_timestamp,
                        "timing_contract": row_timing or self.timing_mode,
                    }
                    for tc in self._target_columns:
                        try:
                            value = float(row.get(tc, ""))
                            pred_dict[tc] = value if math.isfinite(value) else None
                        except (ValueError, KeyError):
                            pred_dict[tc] = None

                    self._predictions[d][stock] = pred_dict
                    self._all_stocks.add(stock)
                    if row_timing:
                        self._timing_contract_counts[row_timing] = (
                            self._timing_contract_counts.get(row_timing, 0) + 1
                        )
                    if "assumed_from_legacy" in row_timing.lower() or not (
                        feature_cutoff_col
                        and available_col
                        and feature_cutoff_ts_col
                        and prediction_ts_col
                        and timing_col
                    ):
                        self._timing_rows_assumed += 1
                    else:
                        self._timing_rows_explicit += 1

                except (KeyError, ValueError) as e:
                    message = f"line {line_number}: {e}"
                    self._load_error_count += 1
                    if len(self._load_errors) < 10:
                        self._load_errors.append(message)
                    logger.debug("Skipping prediction row: %s", message)
                    continue

        if self._duplicate_row_count:
            examples = "; ".join(self._load_errors[:3])
            raise ValueError(
                f"Prediction file {self._csv_path} contains "
                f"{self._duplicate_row_count} duplicate symbol/date rows"
                + (f": {examples}" if examples else "")
            )
        if self.strict_timing and self._load_error_count:
            examples = "; ".join(self._load_errors[:3])
            raise ValueError(
                f"Prediction timing validation failed for {self._load_error_count} rows in "
                f"{self._csv_path}: {examples}"
            )
        self._all_dates = sorted(self._predictions.keys())
        self._loaded = True
        logger.info(
            f"Loaded predictions: {len(self._all_stocks)} stocks, "
            f"{len(self._all_dates)} dates, {len(self._target_columns)} targets"
        )
        return self

    def set_bar_data_source(self, bar_data_source: Optional[DataSource]) -> "PredictionDataSource":
        """Attach the market-data source used for prediction price lookups."""
        self._bar_source = bar_data_source
        return self

    def _parse_date(self, date_str: str) -> Optional[DateType]:
        """Parse date string to DateType. Supports YYYYMMDD and YYYY-MM-DD."""
        date_str = date_str.strip().replace("-", "")
        if len(date_str) == 8:
            try:
                return DateType(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
            except ValueError:
                return None
        return None

    @staticmethod
    def _parse_datetime(value: str) -> Optional[datetime]:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    # ---- Alpha / Score Access ----

    def get_composite_score(self, symbol: str, date: DateType) -> Optional[float]:
        """Return composite_score for a symbol on a specific date."""
        if not self._loaded:
            self.load()
        day_preds = self._predictions.get(date, {})
        sym_pred = day_preds.get(symbol)
        if sym_pred is not None:
            return sym_pred.get("composite_score")
        return None

    def get_alpha_vector(self, symbols: list[str], date: DateType) -> dict[str, float]:
        """Return {symbol: composite_score} for all given symbols on a date.

        Symbols not in predictions for this date get score 0.
        """
        if not self._loaded:
            self.load()
        day_preds = self._predictions.get(date, {})
        result = {}
        for sym in symbols:
            pred = day_preds.get(sym)
            result[sym] = pred["composite_score"] if pred else 0.0
        return result

    def get_target_vector(
        self, symbols: list[str], date: DateType, target_name: str
    ) -> dict[str, float]:
        """Return {symbol: target_value} for a specific prediction target.

        Args:
            symbols: list of stock codes in prediction format (e.g. "000001.SZ")
            date: trading date
            target_name: prediction column name, e.g. 'pred_next_2d_rank_score'

        Returns:
            dict mapping symbol -> target value. Symbols not found get 0.0.
        """
        if not self._loaded:
            self.load()
        day_preds = self._predictions.get(date, {})
        result = {}
        for sym in symbols:
            pred = day_preds.get(sym)
            if pred is not None:
                # target_name may or may not have 'pred_' prefix
                key = target_name if target_name in pred else f"pred_{target_name}"
                value = pred.get(key)
                result[sym] = float(value) if value is not None else 0.0
            else:
                result[sym] = 0.0
        return result

    def get_top_stocks_by_target(
        self,
        date: DateType,
        target_name: str,
        top_k: int = 50,
        min_score: float = -999.0,
    ) -> list[str]:
        """Return top K stocks by a specific prediction target."""
        if not self._loaded:
            self.load()
        day_preds = self._predictions.get(date, {})
        key = (
            target_name
            if target_name in next(iter(day_preds.values()) if day_preds else {}, {})
            else f"pred_{target_name}"
        )
        scored = [
            (sym, float(p[key]))
            for sym, p in day_preds.items()
            if p.get(key) is not None and float(p[key]) >= min_score
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [sym for sym, _ in scored[:top_k]]

    def get_all_scores_for_date(self, date: DateType) -> dict[str, float]:
        """Return {symbol: composite_score} for all stocks on a date."""
        if not self._loaded:
            self.load()
        day_preds = self._predictions.get(date, {})
        return {sym: p["composite_score"] for sym, p in day_preds.items()}

    def get_top_stocks(
        self,
        date: DateType,
        top_k: int = 50,
        min_score: float = 0.0,
    ) -> list[str]:
        """Return top K stock codes by composite_score on a date.

        Args:
            date: trading date
            top_k: number of top stocks to return
            min_score: minimum composite_score threshold (0-100 scale)
        """
        if not self._loaded:
            self.load()
        day_preds = self._predictions.get(date, {})
        scored = [
            (sym, p["composite_score"])
            for sym, p in day_preds.items()
            if p.get("composite_score") is not None and p["composite_score"] >= min_score
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [sym for sym, _ in scored[:top_k]]

    def get_prediction(self, symbol: str, date: DateType, target_name: str) -> Optional[float]:
        """Return a specific prediction target value.

        Args:
            symbol: stock code
            date: trading date
            target_name: e.g., 'pred_next_2d_log_return', 'pred_next_1d_buy_timing'
        """
        if not self._loaded:
            self.load()
        day_preds = self._predictions.get(date, {})
        sym_pred = day_preds.get(symbol)
        if sym_pred is not None:
            key = target_name if target_name in sym_pred else f"pred_{target_name}"
            value = sym_pred.get(key)
            return float(value) if value is not None else None
        return None

    def has_prediction(self, symbol: str, date: DateType) -> bool:
        """Check if predictions exist for a symbol on a date."""
        if not self._loaded:
            self.load()
        return symbol in self._predictions.get(date, {})

    def get_timing_metadata(self, symbol: str, date: DateType) -> dict:
        """Return timing metadata for audit and order construction."""
        if not self._loaded:
            self.load()
        return dict(self._predictions.get(date, {}).get(symbol, {}))

    def available_prediction_dates(
        self, signal_date: DateType, mode: Optional[str] = None
    ) -> list[DateType]:
        """Return prediction dates usable at a signal generated on ``signal_date``."""
        mode = mode or self.timing_mode
        if mode not in {"after_close", "before_open", "legacy_previous_session"}:
            raise ValueError(f"Unsupported prediction timing mode: {mode}")
        if not self._loaded:
            self.load()
        result = []
        for prediction_date in self._all_dates:
            for record in self._predictions[prediction_date].values():
                cutoff = record.get("feature_cutoff_date") or prediction_date
                available = record.get("prediction_available_date") or prediction_date
                if cutoff > signal_date or available > signal_date:
                    continue
                # A before-open/legacy signal cannot consume a row first
                # generated after that session.  The after-close contract is
                # evaluated at the close callback and may consume same-day data.
                if (
                    mode in {"before_open", "legacy_previous_session"}
                    and prediction_date >= signal_date
                ):
                    continue
                result.append(prediction_date)
                break
        return sorted(set(result))

    # ---- Metadata ----

    @property
    def dates(self) -> list[DateType]:
        if not self._loaded:
            self.load()
        return self._all_dates

    @property
    def stocks(self) -> list[str]:
        if not self._loaded:
            self.load()
        return sorted(self._all_stocks)

    @property
    def target_names(self) -> list[str]:
        if not self._loaded:
            self.load()
        return self._target_columns

    def date_range(self) -> tuple[DateType, DateType]:
        if not self._loaded:
            self.load()
        return self._all_dates[0], self._all_dates[-1]

    def stats(self) -> dict:
        """Return summary statistics about the predictions."""
        if not self._loaded:
            self.load()
        all_scores = []
        stocks_per_date = []
        for d in self._all_dates:
            scores = [p["composite_score"] for p in self._predictions[d].values()]
            all_scores.extend(scores)
            stocks_per_date.append(len(scores))

        import statistics

        return {
            "total_dates": len(self._all_dates),
            "total_stocks": len(self._all_stocks),
            "avg_stocks_per_date": statistics.mean(stocks_per_date) if stocks_per_date else 0,
            "score_mean": statistics.mean(all_scores) if all_scores else 0,
            "score_median": statistics.median(all_scores) if all_scores else 0,
            "score_range": (min(all_scores), max(all_scores)) if all_scores else (0, 0),
            "target_columns": self._target_columns,
            "timing_mode": self.timing_mode,
            "strict_timing": self.strict_timing,
            "timing_rows_explicit": self._timing_rows_explicit,
            "timing_rows_assumed": self._timing_rows_assumed,
            "timing_contract_counts": dict(self._timing_contract_counts),
            "timing_load_errors": self._load_error_count,
            "duplicate_row_count": self._duplicate_row_count,
            "rows_with_explicit_earliest_fill": sum(
                1
                for day in self._predictions.values()
                for row in day.values()
                if row.get("earliest_fill_date") is not None
            ),
        }
