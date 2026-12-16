"""Exchange rules used by the simulated execution layer.

The limits below are deliberately date aware.  Applying today's board rule to
the whole history creates false fills around the ChiNext reform and on the
Beijing Stock Exchange, so callers should pass the bar date whenever it is
available.
"""

from datetime import date
from typing import Optional

import numpy as np


CHINEXT_REFORM_DATE = date(2020, 8, 24)
BEIJING_30_PCT_DATE = date(2021, 11, 15)


def _normalise_symbol(symbol: str) -> str:
    return str(symbol).upper().replace(".SZ", "").replace(".SH", "").replace(".BJ", "")


def is_beijing_symbol(symbol: str) -> bool:
    code = _normalise_symbol(symbol)
    return code.startswith(("4", "8", "92"))


def price_limit_ratio(
    symbol: str,
    trade_date: Optional[date] = None,
    is_st: bool = False,
) -> float:
    """Return the normal daily price-limit ratio for a stock.

    IPO first-day exceptions and special auction rules are outside the daily
    OHLCV model.  ST status takes precedence over board defaults.
    """
    code = _normalise_symbol(symbol)
    if is_st or code.startswith(("ST", "*ST")) or code.endswith((".ST", ".*ST")):
        return 0.05
    if is_beijing_symbol(code):
        if trade_date is not None and trade_date < BEIJING_30_PCT_DATE:
            return 0.10
        return 0.30
    if code.startswith("688"):
        return 0.20
    if code.startswith(("300", "301")):
        if trade_date is not None and trade_date < CHINEXT_REFORM_DATE:
            return 0.10
        return 0.20
    return 0.10


def daily_limit_cents(reference, percent, is_st):
    """Vectorized ordinary-session limits in integer cents, rounding each side half up."""
    rate = np.where(is_st & (percent == 10), 5, percent)
    upper = np.maximum(reference + 1, (reference * (100 + rate) + 50) // 100)
    lower = np.maximum(1, np.minimum(reference - 1, (reference * (100 - rate) + 50) // 100))
    return upper, lower


def price_limit_blocks_fill(
    side,
    symbol: str,
    fill_price: float,
    prev_close: Optional[float],
    trade_date: Optional[date] = None,
    is_st: bool = False,
) -> bool:
    """Whether a one-sided limit queue blocks the requested execution."""
    if prev_close is None or prev_close <= 0:
        return False
    ratio = price_limit_ratio(symbol, trade_date=trade_date, is_st=is_st)
    upper = prev_close * (1.0 + ratio)
    lower = prev_close * (1.0 - ratio)
    # Importing OrderSide here avoids a module cycle at import time.
    from .order import OrderSide

    if side == OrderSide.BUY and fill_price >= upper * 0.999:
        return True
    if side == OrderSide.SELL and fill_price <= lower * 1.001:
        return True
    return False
