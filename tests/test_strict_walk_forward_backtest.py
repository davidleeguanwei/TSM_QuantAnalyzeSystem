"""Anti-cheat tests for Layer 3 Regime Filter & Layer 4 Strict Walk-Forward Backtest Engine."""

from __future__ import annotations

from datetime import date, timedelta
from typing import List

import numpy as np
import pytest

from engines.regime_filter import (
    RegimeConfig,
    allocate_vol_scaled_weights,
    classify_market_regime,
)
from engines.strict_walk_forward_backtest import (
    FrictionConfig,
    WalkForwardConfig,
    generate_markdown_report,
    run_strict_walk_forward_backtest,
)
from models.schemas import MarketType, PricePoint, StockRawBundle


def _make_synthetic_bundle(
    ticker: str,
    closes: np.ndarray,
    market: MarketType = "US",
    start_date: date = date(2021, 1, 4),
    volume: int = 500_000,
    open_shift_pct: float = 0.0,
    limit_up_indices: set[int] | None = None,
) -> StockRawBundle:
    pts: List[PricePoint] = []
    cur_date = start_date
    limit_up_indices = limit_up_indices or set()
    for i, c in enumerate(closes):
        while cur_date.weekday() >= 5:
            cur_date += timedelta(days=1)
        c_val = float(c)
        if i in limit_up_indices and i > 0:
            # Flat bar at +10% limit up
            c_val = float(closes[i - 1]) * 1.10
            o_val = h_val = l_val = c_val
        else:
            o_val = c_val * (1.0 + open_shift_pct)
            h_val = max(o_val, c_val) * 1.005
            l_val = min(o_val, c_val) * 0.995
        pts.append(
            PricePoint(
                date=cur_date.isoformat(),
                open=o_val,
                high=h_val,
                low=l_val,
                close=c_val,
                volume=volume,
            )
        )
        cur_date += timedelta(days=1)

    return StockRawBundle(ticker=ticker, name=f"Synth {ticker}", market=market, prices=pts)


def test_regime_filter_classifies_bull_and_bear_without_lookahead():
    """Verify BULL / BEAR regime classification and strict <= as_of_date slicing."""
    n = 400
    t = np.arange(n, dtype=float)
    # First 260 days steady bull, then 140 days sharp bear
    closes = np.where(t < 260, 100.0 * np.exp(0.25 * t / 252.0), 100.0 * np.exp(0.25 * 260 / 252.0 - 0.60 * (t - 260) / 252.0))
    bm = _make_synthetic_bundle("SPY", closes, market="US")

    bull_date = bm.prices[255].date
    bear_date = bm.prices[-1].date

    state_bull = classify_market_regime(bm.prices, market="US", as_of_date=bull_date)
    state_bear = classify_market_regime(bm.prices, market="US", as_of_date=bear_date)

    assert state_bull.regime == "BULL"
    assert state_bull.risk_multiplier == 1.0
    assert state_bear.regime == "BEAR"
    assert state_bear.risk_multiplier == 0.0


def test_strict_walk_forward_zero_lookahead_and_t1_open_execution():
    """Verify T0 signal -> T0+1 Open execution, friction deduction, IS/OOS split, and report generation."""
    rng = np.random.default_rng(2026)
    n = 700
    dt = 1.0 / 252.0

    # Benchmark: steady moderate uptrend with a brief bear dip in the middle
    bm_rets = np.concatenate([
        rng.normal(0.18 * dt, 0.12 * np.sqrt(dt), size=350),
        rng.normal(-0.35 * dt, 0.22 * np.sqrt(dt), size=120),
        rng.normal(0.20 * dt, 0.12 * np.sqrt(dt), size=n - 1 - 470),
    ])
    bm_closes = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(bm_rets)]))
    bm_bundle = _make_synthetic_bundle("SPY", bm_closes, market="US")

    # Asset 1: strong positive drift; Asset 2: negative drift laggard
    a1_rets = rng.normal(0.32 * dt, 0.16 * np.sqrt(dt), size=n - 1)
    a2_rets = rng.normal(-0.20 * dt, 0.24 * np.sqrt(dt), size=n - 1)
    b1 = _make_synthetic_bundle("WIN", 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(a1_rets)])), market="US")
    b2 = _make_synthetic_bundle("LOSE", 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(a2_rets)])), market="US")

    cfg = WalkForwardConfig(
        market="US",
        asset_mode="STOCK",
        lookback_trading_days=252,
        rebalance_step_days=21,
        holding_days=63,
        use_regime_filter=True,
        enforce_liquidity_guard=True,
        friction=FrictionConfig.for_market("US", "STOCK"),
    )
    report = run_strict_walk_forward_backtest(
        asset_bundles={"WIN": b1, "LOSE": b2},
        benchmark_bundle=bm_bundle,
        config=cfg,
    )

    assert report.rebalance_count > 0
    assert len(report.equity_curve) > 100
    assert report.in_sample_metrics is not None
    assert report.out_of_sample_metrics is not None
    assert len(report.regime_breakdown) >= 1

    # Every trade must strictly enter AFTER signal_date (T0+1 Open) and exit AFTER entry_date
    for tr in report.trades:
        assert tr.entry_date > tr.signal_date
        assert tr.exit_date > tr.entry_date
        assert tr.friction_cost > 0.0
        assert tr.net_return < tr.gross_return

    # Gross CAGR must exceed Net CAGR when trades occurred
    if report.trades:
        assert report.full_metrics.gross_cagr > report.full_metrics.net_cagr

    # Markdown report renders cleanly with key sections
    md = generate_markdown_report(report)
    assert "統計檢定判決" in md
    assert "樣本外 (OOS)" in md
    assert "市場體制穩定度拆解" in md


def test_tw_limit_up_lock_defers_entry():
    """Verify TW limit-up lock on T0+1 defers entry to T0+2."""
    rng = np.random.default_rng(11)
    n = 360
    dt = 1.0 / 252.0
    rets = rng.normal(loc=0.40 * dt, scale=0.10 * np.sqrt(dt), size=n - 1)
    closes = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(rets)]))
    bm = _make_synthetic_bundle("0050.TW", closes, market="TW", volume=5_000_000)
    # Lock day 253 (which is min_start_idx=252 + 1)
    stock = _make_synthetic_bundle("2330.TW", closes, market="TW", volume=5_000_000, limit_up_indices={253})

    cfg = WalkForwardConfig(
        market="TW",
        asset_mode="STOCK",
        lookback_trading_days=252,
        rebalance_step_days=21,
        holding_days=21,
        use_regime_filter=True,
        enforce_liquidity_guard=True,
        friction=FrictionConfig.for_market("TW", "STOCK"),
    )
    report = run_strict_walk_forward_backtest(
        asset_bundles={"2330.TW": stock},
        benchmark_bundle=bm,
        config=cfg,
    )
    first_trades = [tr for tr in report.trades if tr.signal_date == bm.prices[252].date]
    assert len(first_trades) == 1
    assert first_trades[0].entry_deferred_days >= 1
    assert first_trades[0].entry_date >= bm.prices[254].date
