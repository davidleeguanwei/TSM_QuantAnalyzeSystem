"""Layer 1: Market data cleaning, liquidity checks, and TW limit-up/down lock detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from models.schemas import MarketType, PricePoint

logger = logging.getLogger(__name__)

# Conservative default 20-day Average Dollar Volume (ADV) liquidity thresholds
DEFAULT_MIN_ADV_TW: float = 50_000_000.0  # NT$ 50M / day
DEFAULT_MIN_ADV_US: float = 5_000_000.0   # US$ 5M / day

# Taiwan daily price limit is +/-10%; treat >= 9.5% move with flat OHLC as limit-locked
TW_LIMIT_RETURN_THRESHOLD: float = 0.095

# Isolated V-spike bad-tick thresholds (strictly avoids touching real crashes/earnings/splits)
ISOLATED_BAD_TICK_JUMP_THRESHOLD: float = 0.50
ISOLATED_BAD_TICK_SNAPBACK_TOLERANCE: float = 0.15
EXTREME_NON_ISOLATED_JUMP_WARNING: float = 0.40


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


def _enforce_ohlc_invariants(open_p: float, high_p: float, low_p: float, close_p: float) -> Tuple[float, float, float, float]:
    """Ensure High >= max(Open, Close, Low) and Low <= min(Open, Close, High) on valid positive OHLC."""
    valid_h = high_p if (np.isfinite(high_p) and high_p > 0.0) else max(open_p, close_p)
    valid_l = low_p if (np.isfinite(low_p) and low_p > 0.0) else min(open_p, close_p)
    fixed_high = max(open_p, close_p, valid_h, valid_l)
    fixed_low = min(open_p, close_p, valid_h, valid_l)
    return open_p, fixed_high, fixed_low, close_p


@dataclass
class _MutableBar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int


def sanitize_price_points(
    prices: Sequence[PricePoint],
    ticker: str = "",
) -> List[PricePoint]:
    """Deduplicate, sort ascending, enforce OHLC invariants, and repair strictly isolated V-spike bad ticks.

    Rules designed for zero false positives on real earnings/crashes/splits:
    1. Drops bars with non-finite or <= 0 Open/Close.
    2. Enforces `High >= max(Open, Close, Low)` and `Low <= min(Open, Close, High)`.
    3. Isolated Close bad tick: repairs ONLY when `|Close_t / Close_{t-1} - 1| >= 50%` AND
       `|Close_{t+1} / Close_{t-1} - 1| <= 15%` (instant next-day snap-back to prior level).
    4. Isolated Open bad tick: repairs ONLY when `|Open_t / Close_{t-1} - 1| >= 50%` AND
       `|Close_t / Close_{t-1} - 1| <= 15%` (protects T+1 Open backtest entry from fat-finger prints).
    5. Non-isolated >= 40% moves are preserved untouched and logged as warnings for review.
    """
    by_date: dict[str, PricePoint] = {}
    for pt in prices:
        if not np.isfinite(pt.close) or pt.close <= 0.0:
            continue
        if not np.isfinite(pt.open) or pt.open <= 0.0:
            continue
        by_date[pt.date] = pt

    sorted_dates = sorted(by_date.keys())
    if not sorted_dates:
        return []

    raw_rows: List[_MutableBar] = []
    for d in sorted_dates:
        pt = by_date[d]
        o, h, l, c = _enforce_ohlc_invariants(
            float(pt.open), float(pt.high), float(pt.low), float(pt.close)
        )
        raw_rows.append(_MutableBar(date=d, open=o, high=h, low=l, close=c, volume=max(0, pt.volume)))

    n = len(raw_rows)
    tag = ticker or "UNKNOWN"

    # Pass 1: Detect & repair strictly isolated Close V-spikes (requires prev and next bar)
    for i in range(1, n - 1):
        prev_c = raw_rows[i - 1].close
        curr_c = raw_rows[i].close
        next_c = raw_rows[i + 1].close
        if prev_c <= 0.0:
            continue

        jump_dev = abs(curr_c / prev_c - 1.0)
        snap_dev = abs(next_c / prev_c - 1.0)
        if jump_dev >= ISOLATED_BAD_TICK_JUMP_THRESHOLD and snap_dev <= ISOLATED_BAD_TICK_SNAPBACK_TOLERANCE:
            repaired_c = round((prev_c + next_c) / 2.0, 6)
            curr_o = raw_rows[i].open
            repaired_o = repaired_c if abs(curr_o / prev_c - 1.0) >= ISOLATED_BAD_TICK_JUMP_THRESHOLD else curr_o
            ro, rh, rl, rc = _enforce_ohlc_invariants(
                repaired_o, max(repaired_o, repaired_c), min(repaired_o, repaired_c), repaired_c
            )
            logger.warning(
                "Repaired isolated Close bad tick for %s on %s: %.4f -> %.4f (prev=%.4f, next=%.4f)",
                tag,
                raw_rows[i].date,
                curr_c,
                rc,
                prev_c,
                next_c,
            )
            raw_rows[i].open, raw_rows[i].high, raw_rows[i].low, raw_rows[i].close = ro, rh, rl, rc
        elif jump_dev >= EXTREME_NON_ISOLATED_JUMP_WARNING:
            logger.warning(
                "Extreme non-isolated daily move for %s on %s: %.2f%% (prev=%.4f, curr=%.4f, next=%.4f). Preserved intact.",
                tag,
                raw_rows[i].date,
                (curr_c / prev_c - 1.0) * 100.0,
                prev_c,
                curr_c,
                next_c,
            )

    # Pass 2: Detect & repair isolated fat-finger Open prints when Close stays normal
    for i in range(1, n):
        prev_c = raw_rows[i - 1].close
        curr_o = raw_rows[i].open
        curr_h = raw_rows[i].high
        curr_l = raw_rows[i].low
        curr_c = raw_rows[i].close
        if prev_c <= 0.0:
            continue
        open_dev = abs(curr_o / prev_c - 1.0)
        close_dev = abs(curr_c / prev_c - 1.0)
        if open_dev >= ISOLATED_BAD_TICK_JUMP_THRESHOLD and close_dev <= ISOLATED_BAD_TICK_SNAPBACK_TOLERANCE:
            repaired_o = round((prev_c + curr_c) / 2.0, 6)
            # Re-clamp High/Low if the fat-finger Open was the sole reason High/Low stretched
            clean_h = max(repaired_o, curr_c) if abs(curr_h / prev_c - 1.0) >= ISOLATED_BAD_TICK_JUMP_THRESHOLD else curr_h
            clean_l = min(repaired_o, curr_c) if abs(curr_l / prev_c - 1.0) >= ISOLATED_BAD_TICK_JUMP_THRESHOLD else curr_l
            ro, rh, rl, rc = _enforce_ohlc_invariants(repaired_o, clean_h, clean_l, curr_c)
            logger.warning(
                "Repaired isolated Open bad tick for %s on %s: %.4f -> %.4f (prev_close=%.4f, close=%.4f)",
                tag,
                raw_rows[i].date,
                curr_o,
                ro,
                prev_c,
                curr_c,
            )
            raw_rows[i].open, raw_rows[i].high, raw_rows[i].low, raw_rows[i].close = ro, rh, rl, rc

    return [
        PricePoint(
            date=r.date,
            open=r.open,
            high=r.high,
            low=r.low,
            close=r.close,
            volume=r.volume,
        )
        for r in raw_rows
    ]


def clean_and_enrich_prices(
    prices: Sequence[PricePoint],
    market: MarketType,
    ticker: str = "",
) -> List[CleanedPriceBar]:
    """Sanitize OHLCV (invariants + isolated bad-tick guard) and tag TW limit-lock days."""
    sanitized = sanitize_price_points(prices, ticker=ticker)
    bars: List[CleanedPriceBar] = []
    prev_close: Optional[float] = None

    for pt in sanitized:
        open_p = float(pt.open)
        high_p = float(pt.high)
        low_p = float(pt.low)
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
                date=pt.date,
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
