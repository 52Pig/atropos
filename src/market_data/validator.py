"""Pre-flight validation for bars and point-in-time market data."""

from dataclasses import dataclass, field
from datetime import date as DateType, timedelta
from typing import Callable, Optional
import math
from bisect import bisect_right

from .schema import Bar
from execution.market_rules import price_limit_ratio


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def merge(self, other: "ValidationReport") -> "ValidationReport":
        return ValidationReport(
            self.errors + other.errors,
            self.warnings + other.warnings,
            {**self.stats, **other.stats},
        )


class DataValidator:
    """Validate OHLCV without treating missing sessions as daily bars."""

    def __init__(self, strict: bool = True):
        self.strict = strict

    @staticmethod
    def _ohlc_tolerance(bar: Bar) -> float:
        return max(0.011, max(bar.open, bar.high, bar.low, bar.close) * 0.002)

    @staticmethod
    def _session_gap(
        previous: DateType, current: DateType, trading_days: Optional[list[DateType]]
    ) -> int:
        if trading_days:
            return max(
                1, bisect_right(trading_days, current) - bisect_right(trading_days, previous)
            )
        count = 0
        d = previous
        while d < current:
            d += timedelta(days=1)
            if d.weekday() < 5:
                count += 1
        return max(1, count)

    def _price_limit(
        self, symbol: str, trade_date: Optional[DateType] = None, is_st: bool = False
    ) -> float:
        return price_limit_ratio(symbol, trade_date=trade_date, is_st=is_st)

    def validate_symbol(
        self,
        symbol: str,
        bars: list[Bar],
        trading_days: Optional[list[DateType]] = None,
        is_st_resolver: Optional[Callable[[str, DateType], bool]] = None,
    ) -> ValidationReport:
        report = ValidationReport()
        if not bars:
            report.errors.append(f"{symbol}: no bars found")
            return report
        report.stats.update(
            {"symbol": symbol, "bar_count": len(bars), "date_range": (bars[0].date, bars[-1].date)}
        )
        for i in range(1, len(bars)):
            if bars[i].date <= bars[i - 1].date:
                report.errors.append(
                    f"{symbol}: non-monotonic dates at {bars[i - 1].date} -> {bars[i].date}"
                )

        for bar in bars:
            values = (bar.open, bar.high, bar.low, bar.close, bar.amount, bar.adj_factor)
            if any(not math.isfinite(float(value)) for value in values):
                report.errors.append(
                    f"{symbol} {bar.date}: non-finite OHLC/amount/adjustment value"
                )
                continue
            if bar.volume < 0:
                report.errors.append(f"{symbol} {bar.date}: negative volume {bar.volume}")
            if min(bar.open, bar.high, bar.low, bar.close) <= 0:
                report.errors.append(f"{symbol} {bar.date}: OHLC prices must be positive")
            if bar.high < bar.low:
                report.errors.append(f"{symbol} {bar.date}: high < low")
            upper_gap = max(bar.open, bar.close) - bar.high
            lower_gap = bar.low - min(bar.open, bar.close)
            tolerance = self._ohlc_tolerance(bar)
            if upper_gap > tolerance or lower_gap > tolerance:
                report.errors.append(
                    f"{symbol} {bar.date}: OHLC values fall outside high/low range"
                )
            elif upper_gap > 0 or lower_gap > 0:
                report.warnings.append(
                    f"{symbol} {bar.date}: OHLC range differs by rounding tolerance"
                )
            if bar.amount < 0:
                report.errors.append(f"{symbol} {bar.date}: negative amount {bar.amount}")
            elif bar.amount == 0 and bar.volume > 0:
                report.warnings.append(f"{symbol} {bar.date}: missing or invalid traded amount")
            if bar.adj_factor <= 0:
                report.errors.append(f"{symbol} {bar.date}: adjustment factor must be positive")

        previous = None
        for bar in bars:
            if previous is not None and previous.close > 0:
                gap = self._session_gap(previous.date, bar.date, trading_days)
                is_st = bool(is_st_resolver(symbol, bar.date)) if is_st_resolver else False
                limit = self._price_limit(symbol, trade_date=bar.date, is_st=is_st)
                factor_changed = abs(bar.adj_factor - previous.adj_factor) > 1e-9
                reference = bar.prev_close if bar.prev_close is not None else previous.close
                if factor_changed:
                    report.warnings.append(
                        f"{symbol} {bar.date}: adjustment factor boundary; price-limit comparison requires adjusted/raw reference"
                    )
                else:
                    change = bar.close / reference - 1.0 if reference > 0 else 0.0
                    # Apply the same price rounding slack as the execution
                    # checks.  Comparing ``change`` to ``limit * 1.001`` is
                    # too strict because the exchange publishes a two-decimal
                    # reference price.
                    upper = (1.0 + limit) ** gap * 1.001 - 1.0
                    lower = 1.0 - (1.0 - limit) ** gap * 0.999
                    if change > upper or change < -lower:
                        if gap > 1:
                            report.warnings.append(
                                f"{symbol} {bar.date}: price change after {gap - 1} missing/suspended sessions exceeds cumulative limit; review reference price/data"
                            )
                        elif change > upper:
                            prefix = (
                                "possible corporate-action/data-scale jump; "
                                if change > (1.0 + limit) * 1.05 - 1.0
                                else ""
                            )
                            report.warnings.append(
                                f"{symbol} {bar.date}: {prefix}close {bar.close} exceeds limit upper {reference * (1 + limit):.2f}"
                            )
                        else:
                            prefix = (
                                "possible corporate-action/data-scale jump; "
                                if change < (1.0 - limit) * 0.95 - 1.0
                                else ""
                            )
                            report.warnings.append(
                                f"{symbol} {bar.date}: {prefix}close {bar.close} below limit lower {reference * (1 - limit):.2f}"
                            )
                    elif gap > 1 and abs(change) > limit * 0.8:
                        report.warnings.append(
                            f"{symbol} {bar.date}: price change spans {gap - 1} missing/suspended sessions; cumulative limit check used"
                        )
            previous = bar

        zero_vol = sum(1 for b in bars if b.volume == 0)
        if zero_vol:
            report.warnings.append(f"{symbol}: {zero_vol} days with zero volume")
        return report

    def validate_all(self, bars_dict: dict[str, list[Bar]]) -> ValidationReport:
        merged = ValidationReport()
        for symbol, bars in bars_dict.items():
            report = self.validate_symbol(symbol, bars)
            merged.errors.extend(report.errors)
            merged.warnings.extend(report.warnings)
        merged.stats.update(
            {"total_symbols": len(bars_dict), "total_bars": sum(map(len, bars_dict.values()))}
        )
        return merged

    def validate_source(
        self, data_source, symbols: list[str], start: DateType, end: DateType
    ) -> ValidationReport:
        merged = ValidationReport()
        trading_days = (
            data_source.get_trading_days(start, end)
            if hasattr(data_source, "get_trading_days")
            else []
        )
        resolver = getattr(data_source, "get_is_st", None)
        validated = skipped = 0
        for symbol in symbols:
            bars = data_source.get_bars([symbol], start, end).get(symbol, [])
            if not bars:
                skipped += 1
                continue
            report = self.validate_symbol(symbol, bars, trading_days, resolver)
            merged.errors.extend(report.errors)
            merged.warnings.extend(report.warnings)
            validated += 1
        merged.stats.update(
            {
                "total_symbols": len(symbols),
                "validated_symbols": validated,
                "skipped_empty_symbols": skipped,
                "trading_days_used": len(trading_days),
            }
        )
        categories = {
            "price_limit": 0,
            "corporate_action_suspect": 0,
            "suspension_gap": 0,
            "adjustment_boundary": 0,
            "missing_amount": 0,
            "zero_volume": 0,
            "ohlc_rounding": 0,
            "other": 0,
        }
        for warning in merged.warnings:
            if "possible corporate-action/data-scale jump" in warning:
                categories["corporate_action_suspect"] += 1
            elif "missing/suspended" in warning or "spans" in warning:
                categories["suspension_gap"] += 1
            elif "adjustment factor boundary" in warning:
                categories["adjustment_boundary"] += 1
            elif "exceeds limit" in warning or "below limit" in warning:
                categories["price_limit"] += 1
            elif "missing or invalid traded amount" in warning:
                categories["missing_amount"] += 1
            elif "days with zero volume" in warning:
                categories["zero_volume"] += 1
            elif "OHLC range differs by rounding tolerance" in warning:
                categories["ohlc_rounding"] += 1
            else:
                categories["other"] += 1
        merged.stats["warning_categories"] = categories
        if hasattr(data_source, "get_metadata_coverage"):
            merged.stats["metadata_coverage"] = data_source.get_metadata_coverage()
        return merged
