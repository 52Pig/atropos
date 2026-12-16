"""Core data structures for market and fundamental data."""

from dataclasses import dataclass
from datetime import date as DateType
from typing import Optional


@dataclass(frozen=True)
class Bar:
    """Single OHLCV bar for a stock on a given trading day."""

    symbol: str
    date: DateType
    open: float
    high: float
    low: float
    close: float
    volume: int  # shares traded
    amount: float  # CNY turnover
    adj_factor: float = 1.0  # cumulative forward adjustment factor
    price_mode: str = "raw"  # raw source prices or prices normalized to adjusted mode
    # Optional exchange/vendor reference previous close.  It is kept separate
    # from the previous row because a stock may have been suspended for one or
    # more sessions, or the vendor may publish an official ex-right reference.
    prev_close: Optional[float] = None

    @property
    def vwap(self) -> float:
        if self.volume > 0:
            return self.amount / self.volume
        return self.close

    @property
    def typical_price(self) -> float:
        return (self.high + self.low + self.close) / 3.0

    def adjusted_close(self) -> float:
        return self.close if self.price_mode == "adjusted" else self.close * self.adj_factor


@dataclass(frozen=True)
class FundamentalRecord:
    """Fundamental data snapshot for a stock on a given date."""

    symbol: str
    date: DateType
    market_cap: float = 0.0  # total market cap in CNY
    float_market_cap: float = 0.0  # free-float market cap
    pe_ratio: float = 0.0  # P/E (ttm)
    pb_ratio: float = 0.0  # P/B
    sector: str = ""  # Shenwan sector code
    industry: str = ""  # Shenwan industry name
    total_shares: int = 0  # total shares outstanding
    float_shares: int = 0  # free-float shares

    @property
    def log_market_cap(self) -> float:
        import math

        return math.log(self.market_cap) if self.market_cap > 0 else 0.0


@dataclass(frozen=True)
class CorporateAction:
    """Corporate action event: dividend, split, rights issue."""

    symbol: str
    ex_date: DateType
    action_type: str  # "dividend", "split", "rights"
    cash_dividend: float = 0.0  # per share
    share_dividend: float = 0.0  # shares per share held (bonus)
    split_ratio: float = 1.0  # new/old
    rights_price: float = 0.0
    rights_ratio: float = 0.0

    def validate(self) -> list[str]:
        """Return input errors without silently accepting an incomplete action."""
        import math

        errors: list[str] = []
        action_type = str(self.action_type).strip().lower()
        if action_type not in {"dividend", "cash_dividend", "split", "bonus", "rights"}:
            errors.append(f"unsupported action_type={self.action_type!r}")
        for name in (
            "cash_dividend",
            "share_dividend",
            "split_ratio",
            "rights_price",
            "rights_ratio",
        ):
            value = getattr(self, name)
            if not math.isfinite(float(value)):
                errors.append(f"{name} must be finite")
            elif value < 0:
                errors.append(f"{name} must be non-negative")
        if action_type in {"split", "bonus"} and self.split_ratio <= 0:
            errors.append("split_ratio must be positive for split/bonus actions")
        if action_type == "rights":
            if self.rights_ratio <= 0:
                errors.append("rights_ratio must be positive for rights actions")
            if self.rights_price <= 0:
                errors.append("rights_price must be positive for rights actions")
        return errors
