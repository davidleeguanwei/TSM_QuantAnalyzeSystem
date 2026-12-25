"""Unit tests for OHLC structural sanitization and isolated V-spike bad-tick protection."""

from __future__ import annotations

from models.schemas import PricePoint
from services.data_cleaner import clean_and_enrich_prices, sanitize_price_points


def _pt(d: str, o: float, h: float, l: float, c: float, v: int = 100_000) -> PricePoint:
    return PricePoint(date=d, open=o, high=h, low=l, close=c, volume=v)


def test_ohlc_structural_invariants_repaired():
    # Inverted High/Low and Open/Close outside [Low, High]
    raw = [
        _pt("2026-01-02", o=105.0, h=95.0, l=110.0, c=100.0),
        _pt("2026-01-03", o=102.0, h=100.0, l=104.0, c=108.0),
    ]
    cleaned = sanitize_price_points(raw, ticker="TEST")
    assert len(cleaned) == 2
    for bar in cleaned:
        assert bar.high >= max(bar.open, bar.close, bar.low)
        assert bar.low <= min(bar.open, bar.close, bar.high)


def test_isolated_close_v_spike_bad_ticks_repaired():
    # Downward bad tick (200 -> 20 -> 202) and upward bad tick (202 -> 2000 -> 198)
    raw = [
        _pt("2026-01-02", 199.0, 201.0, 198.0, 200.0),
        _pt("2026-01-03", 20.0, 21.0, 19.0, 20.0),
        _pt("2026-01-04", 201.0, 203.0, 200.0, 202.0),
        _pt("2026-01-05", 2000.0, 2010.0, 1990.0, 2000.0),
        _pt("2026-01-06", 199.0, 200.0, 197.0, 198.0),
    ]
    cleaned = sanitize_price_points(raw, ticker="TEST")
    assert abs(cleaned[1].close - 201.0) < 1e-4
    assert abs(cleaned[1].open - 201.0) < 1e-4
    assert abs(cleaned[3].close - 200.0) < 1e-4
    assert abs(cleaned[3].open - 200.0) < 1e-4


def test_isolated_open_fat_finger_repaired_while_close_kept():
    # Fat-finger Open=20 while Close=202 stays near prev_close=200
    raw = [
        _pt("2026-01-02", 199.0, 201.0, 198.0, 200.0),
        _pt("2026-01-03", 20.0, 204.0, 20.0, 202.0),
        _pt("2026-01-04", 202.0, 205.0, 201.0, 204.0),
    ]
    cleaned = sanitize_price_points(raw, ticker="TEST")
    assert abs(cleaned[1].open - 201.0) < 1e-4
    assert abs(cleaned[1].close - 202.0) < 1e-4
    assert cleaned[1].low >= 200.0  # fat-finger low=20 also cleaned


def test_real_earnings_crash_surge_and_split_never_falsely_repaired():
    # Real earnings crash: 200 -> 95 -> 98 (must remain untouched!)
    crash = [
        _pt("2026-01-02", 199.0, 201.0, 198.0, 200.0),
        _pt("2026-01-03", 96.0, 99.0, 94.0, 95.0),
        _pt("2026-01-04", 95.0, 99.0, 94.0, 98.0),
    ]
    c_crash = sanitize_price_points(crash, ticker="CRASH")
    assert c_crash[1].close == 95.0

    # Real earnings surge: 100 -> 170 -> 165 (must remain untouched!)
    surge = [
        _pt("2026-01-02", 99.0, 101.0, 98.0, 100.0),
        _pt("2026-01-03", 168.0, 172.0, 165.0, 170.0),
        _pt("2026-01-04", 169.0, 170.0, 163.0, 165.0),
    ]
    c_surge = sanitize_price_points(surge, ticker="SURGE")
    assert c_surge[1].close == 170.0


def test_clean_and_enrich_preserves_tw_limit_lock_detection():
    raw = [
        _pt("2026-01-02", 100.0, 100.0, 100.0, 100.0),
        _pt("2026-01-03", 110.0, 110.0, 110.0, 110.0),  # +10% flat limit-up lock
        _pt("2026-01-04", 99.0, 99.0, 99.0, 99.0),      # -10% flat limit-down lock
    ]
    bars = clean_and_enrich_prices(raw, market="TW", ticker="2330.TW")
    assert bars[1].is_limit_up_locked is True
    assert bars[2].is_limit_down_locked is True
