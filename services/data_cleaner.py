"""Layer 1: Market data cleaning, liquidity checks, and TW limit-up/down lock detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from models.schemas import MarketType, PricePoint

# Conservative default 20-day Average Dollar Volume (ADV) liquidity thresholds
DEFAULT_MIN_ADV_TW: float = 50_000_000.0  # NT$ 50M / day
DEFAULT_MIN_ADV_US: float = 5_000_000.0   # US$ 5M / day

# Taiwan daily price limit is +/-10%; treat >= 9.5% move with flat OHLC as limit-locked
TW_LIMIT_RETURN_THRESHOLD: float = 0.095


@dataclass(frozen=True)
class CleanedPriceBar:
    """Validated OHLCV bar enriched with dollar volume and limit-lock execution flags."""

    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    dollar_volume: float
    is_limit_up_locked: bool
    is_limit_down_locked: bool


def clean_and_enrich_prices(
    prices: Sequence[PricePoint],
    market: MarketType,
) -> List[CleanedPriceBar]:
    """Sort strictly ascending, deduplicate by date, validate prices, and tag TW limit-lock days."""
    by_date: dict[str, PricePoint] = {}
    for pt in prices:
        if not np.isfinite(pt.close) or pt.close <= 0.0:
            continue
        if not np.isfinite(pt.open) or pt.open <= 0.0:
            continue
        by_date[pt.date] = pt

    sorted_dates = sorted(by_date.keys())
    bars: List[CleanedPriceBar] = []
    prev_close: Optional[float] = None

    for d in sorted_dates:
        pt = by_date[d]
        open_p = float(pt.open)
        high_p = float(pt.high) if np.isfinite(pt.high) and pt.high > 0.0 else max(open_p, float(pt.close))
        low_p = float(pt.low) if np.isfinite(pt.low) and pt.low > 0.0 else min(open_p, float(pt.close))
        close_p = float(pt.close)
        vol = max(0, int(pt.volume))
        dollar_vol = close_p * float(vol)

        is_limit_up = False
        is_limit_down = False
        if market == "TW" and prev_close is not None and prev_close > 0.0:
            daily_ret = (close_p - prev_close) / prev_close
            is_flat_bar = np.isclose(high_p, low_p, rtol=1e-4, atol=1e-4)
            if is_flat_bar and daily_ret >= TW_LIMIT_RETURN_THRESHOLD:
                is_limit_up = True
            elif is_flat_bar and daily_ret <= -TW_LIMIT_RETURN_THRESHOLD:
                is_limit_down = True

        bars.append(
            CleanedPriceBar(
                date=d,
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=vol,
                dollar_volume=dollar_vol,
                is_limit_up_locked=is_limit_up,
                is_limit_down_locked=is_limit_down,
            )
        )
        prev_close = close_p

    return bars


def compute_adv_20d(prices: Sequence[PricePoint]) -> float:
    """Compute 20-day Average Dollar Volume (Close * Volume) strictly from the latest <= 20 bars."""
    if not prices:
        return 0.0
    sorted_pts = sorted(prices, key=lambda p: p.date)
    tail = sorted_pts[-20:]
    dvols = [float(p.close) * max(0, int(p.volume)) for p in tail if np.isfinite(p.close) and p.close > 0.0]
    if not dvols:
        return 0.0
    return float(np.mean(dvols))


def check_liquidity_guard(
    prices: Sequence[PricePoint],
    market: MarketType,
    min_adv_tw: float = DEFAULT_MIN_ADV_TW,
    min_adv_us: float = DEFAULT_MIN_ADV_US,
) -> Tuple[bool, float, Optional[str]]:
    """Verify 20-day average dollar volume meets institutional minimum liquidity."""
    adv = compute_adv_20d(prices)
    threshold = min_adv_tw if market == "TW" else min_adv_us
    if adv < threshold:
        unit = "NT$" if market == "TW" else "US$"
        return (
            False,
            adv,
            f"流動性不足 (近20日均成交金額 {unit}{adv:,.0f} < 門檻 {unit}{threshold:,.0f})",
        )
    return True, adv, None
