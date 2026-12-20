"""Hand-verified accounting unit tests for Multi-Asset DCA Buy & Hold Benchmark Engine."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Optional

import pytest

from engines.dca_benchmark import (
    DCAConfig,
    compute_xirr,
    generate_dca_markdown_report,
    resolve_dca_schedule,
    run_dca_benchmark,
)
from models.schemas import MarketType
from services.raw_dividend_fetcher import RawAssetHistory, RawMarketBar


def _make_weekday_bars(
    start: date,
    end: date,
    default_price: float = 100.0,
    price_overrides: Optional[Dict[str, float]] = None,
    dividends: Optional[Dict[str, float]] = None,
    splits: Optional[Dict[str, float]] = None,
    holidays: Optional[set[str]] = None,
) -> List[RawMarketBar]:
    """Generate weekday RawMarketBar series with explicit prices, dividends, splits, and holidays."""
    price_overrides = price_overrides or {}
    dividends = dividends or {}
    splits = splits or {}
    holidays = holidays or set()

    bars: List[RawMarketBar] = []
    cur = start
    while cur <= end:
        d_str = cur.isoformat()
        if cur.weekday() < 5 and d_str not in holidays:
            px = price_overrides.get(d_str, default_price)
            bars.append(
                RawMarketBar(
                    date=d_str,
                    open=px,
                    high=px,
                    low=px,
                    close=px,
                    volume=1_000_000,
                    dividend=dividends.get(d_str, 0.0),
                    stock_split=splits.get(d_str, 0.0),
                )
            )
        cur += timedelta(days=1)
    return bars


def test_allocation_weight_validation():
    """Allocation weights must sum to 1.0 within 1e-6 tolerance."""
    with pytest.raises(ValueError, match="權重總和必須等於 1.0"):
        DCAConfig(
            start_date="2024-01-01",
            end_date="2024-12-31",
            market="TW",
            allocation={"0050.TW": 0.6, "0056.TW": 0.35},
            monthly_contribution=10000.0,
        )

    cfg = DCAConfig(
        start_date="2024-01-01",
        end_date="2024-12-31",
        market="TW",
        allocation={"0050.TW": 0.6, "0056.TW": 0.4},
        monthly_contribution=10000.0,
    )
    assert sum(cfg.allocation.values()) == pytest.approx(1.0)


def test_holiday_and_short_month_rollover():
    """Verify weekend/holiday rollover and Feb 30 clamping to next valid trading day."""
    # 2024-02-10 is Saturday -> should roll to Monday 2024-02-12 (if 02-12 is holiday, roll to 02-13)
    bars = _make_weekday_bars(
        start=date(2024, 2, 1),
        end=date(2024, 3, 5),
        holidays={"2024-02-12"},
    )
    trading_dates = [b.date for b in bars]

    sched_10, logs_10 = resolve_dca_schedule(trading_dates, "2024-02-01", "2024-03-05", investment_day=10)
    assert "2024-02-13" in sched_10
    assert any("2024-02-10" in lg and "2024-02-13" in lg for lg in logs_10)

    # investment_day=30 in Feb 2024 (leap year -> clamps to Feb 29, which is Thursday)
    sched_30, _ = resolve_dca_schedule(trading_dates, "2024-02-01", "2024-03-05", investment_day=30)
    assert "2024-02-29" in sched_30


def test_hand_calculated_buy_fee_inclusive_and_exclusive():
    """Hand-verified accounting proof: buy fees are explicitly included in total_invested_capital."""
    bars = _make_weekday_bars(date(2024, 1, 2), date(2024, 1, 31), default_price=100.0)
    hist = {"AAA": RawAssetHistory(ticker="AAA", name="Asset A", market="TW", bars=bars)}

    # Mode 1: inclusive (Budget=10,000, price=100, fee=1%, min_fee=20, integer shares)
    # 99 shares * 100 = 9,900 stock_cost + 99 fee = 9,999 <= 10,000; idle cash = 1.0
    cfg_inc = DCAConfig(
        start_date="2024-01-02",
        end_date="2024-01-31",
        market="TW",
        allocation={"AAA": 1.0},
        monthly_contribution=10000.0,
        investment_day=10,
        buy_fee_rate=0.01,
        fee_discount=1.0,
        min_fee=20.0,
        fee_mode="inclusive",
        allow_fractional=False,
    )
    rep_inc = run_dca_benchmark(hist, cfg_inc)
    s_inc = rep_inc.summary
    assert s_inc.total_invested_capital == pytest.approx(9999.0)
    assert s_inc.net_stock_cost == pytest.approx(9900.0)
    assert s_inc.total_external_fees == pytest.approx(99.0)
    assert s_inc.ending_external_idle_cash == pytest.approx(1.0)
    assert s_inc.ending_holdings_value == pytest.approx(9900.0)
    # Net profit = ending_holdings(9900) - invested_capital(9999) = -99 (pure fee drag, zero phantom gain from idle cash)
    assert s_inc.net_profit == pytest.approx(-99.0)

    # Mode 2: exclusive (Budget=10,000 buys full 100 shares=10,000 + 100 fee on top = 10,100 principal)
    cfg_exc = cfg_inc.model_copy(update={"fee_mode": "exclusive"})
    rep_exc = run_dca_benchmark(hist, cfg_exc)
    s_exc = rep_exc.summary
    assert s_exc.total_invested_capital == pytest.approx(10100.0)
    assert s_exc.net_stock_cost == pytest.approx(10000.0)
    assert s_exc.total_external_fees == pytest.approx(100.0)
    assert s_exc.ending_external_idle_cash == pytest.approx(0.0)
    assert s_exc.net_profit == pytest.approx(-100.0)


def test_hand_calculated_real_drip_zero_lookahead_and_no_principal_inflation():
    """Hand-verified DRIP proof:
    - Jan 10: buy 100 shares @ 100 = 10,000 (external principal = 10,000)
    - Jan 15 (Ex-Div): $5/share gross = 500; 20% tax = 100; net = 400; pay_delay = 5 trading days -> Jan 22
    - Jan 15..19: NO DRIP buy yet (zero look-ahead!)
    - Jan 22 (Pay Date, price=80): buys 400 / 80 = 5.0 shares -> total 105 shares
    - External principal MUST remain 10,000 (NOT 10,400!)
    - Jan 31 (price=100): holdings = 10,500, net_profit = +500, ROI = +5.0%
    """
    bars = _make_weekday_bars(
        start=date(2024, 1, 2),
        end=date(2024, 1, 31),
        default_price=100.0,
        price_overrides={"2024-01-22": 80.0},
        dividends={"2024-01-15": 5.0},
    )
    hist = {"DIV": RawAssetHistory(ticker="DIV", name="Dividend Asset", market="US", bars=bars)}

    cfg = DCAConfig(
        start_date="2024-01-02",
        end_date="2024-01-31",
        market="US",
        allocation={"DIV": 1.0},
        monthly_contribution=10000.0,
        investment_day=10,
        buy_fee_rate=0.0,
        min_fee=0.0,
        allow_fractional=True,
        dividend_tax_rate=0.20,
        dividend_pay_delay_days=5,
        reinvest_immediately=True,
    )
    rep = run_dca_benchmark(hist, cfg)
    s = rep.summary

    drip_txs = [tx for tx in rep.transactions if tx.event_type == "DRIP_BUY"]
    assert len(drip_txs) == 1
    assert drip_txs[0].date == "2024-01-22"  # Strictly 5 trading days after 2024-01-15
    assert drip_txs[0].shares_bought == pytest.approx(5.0)
    assert drip_txs[0].external_principal_added == 0.0

    # Verify principal was NEVER inflated by DRIP
    assert s.total_invested_capital == pytest.approx(10000.0)
    assert s.total_dividends_gross == pytest.approx(500.0)
    assert s.total_dividend_tax == pytest.approx(100.0)
    assert s.total_dividends_net == pytest.approx(400.0)
    assert s.total_drip_reinvested == pytest.approx(400.0)
    assert s.ending_holdings_value == pytest.approx(10500.0)
    assert s.final_portfolio_value == pytest.approx(10500.0)
    assert s.net_profit == pytest.approx(500.0)
    assert s.total_roi_pct == pytest.approx(0.05)


def test_integer_share_leftover_cash_rollover_and_stock_split_continuity():
    """Verify integer-share leftover cash rolls over into month 2 AND 10-for-1 split preserves NAV."""
    # Jan 10: budget 1500, price 1000 -> 1 share (1000), idle 500, principal 1000
    # Jan 20 (Sat -> no bar), Jan 22: 10-for-1 split, price drops 1000 -> 100 -> 1 share becomes 10 shares (value=1000)
    # Feb 12 (Feb 10 Sat -> rolls to Feb 12): budget 1500 + idle 500 = 2000, price 100 -> 20 shares (2000), principal 3000
    overrides = {}
    cur = date(2024, 1, 2)
    while cur <= date(2024, 2, 29):
        overrides[cur.isoformat()] = 1000.0 if cur < date(2024, 1, 22) else 100.0
        cur += timedelta(days=1)

    bars = _make_weekday_bars(
        start=date(2024, 1, 2),
        end=date(2024, 2, 29),
        price_overrides=overrides,
        splits={"2024-01-22": 10.0},
    )
    hist = {
        "SPL": RawAssetHistory(
            ticker="SPL",
            name="Split Corp",
            market="US",
            prices_are_split_adjusted=False,
            bars=bars,
        )
    }

    cfg = DCAConfig(
        start_date="2024-01-02",
        end_date="2024-02-29",
        market="US",
        allocation={"SPL": 1.0},
        monthly_contribution=1500.0,
        investment_day=10,
        buy_fee_rate=0.0,
        min_fee=0.0,
        allow_fractional=False,
    )
    rep = run_dca_benchmark(hist, cfg)
    s = rep.summary

    assert rep.asset_summaries[0].ending_shares == pytest.approx(30.0)
    assert s.total_invested_capital == pytest.approx(3000.0)
    assert s.ending_external_idle_cash == pytest.approx(0.0)
    assert s.ending_holdings_value == pytest.approx(3000.0)
    assert s.twrr_total == pytest.approx(0.0, abs=1e-6)  # Zero price change net of split!


def test_xirr_and_equity_dataframe_and_markdown_export():
    """Verify exact XIRR math, DataFrame schema, and Markdown report generation."""
    # Exact 10% 1-year return (365 days)
    xirr = compute_xirr([("2023-01-01", -10000.0), ("2024-01-01", 11000.0)])
    assert xirr == pytest.approx(0.10, abs=1e-4)

    bars_a = _make_weekday_bars(date(2024, 1, 2), date(2024, 3, 29), default_price=100.0)
    bars_b = _make_weekday_bars(date(2024, 1, 2), date(2024, 3, 29), default_price=50.0)
    histories = {
        "0050.TW": RawAssetHistory(ticker="0050.TW", name="元大台灣50", market="TW", bars=bars_a),
        "0056.TW": RawAssetHistory(ticker="0056.TW", name="元大高股息", market="TW", bars=bars_b),
    }
    cfg = DCAConfig(
        start_date="2024-01-02",
        end_date="2024-03-29",
        market="TW",
        allocation={"0050.TW": 0.6, "0056.TW": 0.4},
        monthly_contribution=10000.0,
        investment_day=10,
        buy_fee_rate=0.001425,
        fee_discount=0.6,
        min_fee=1.0,
    )
    rep = run_dca_benchmark(histories, cfg)
    df = rep.to_equity_dataframe()
    for col in ("Date", "Cumulative_Principal", "Total_Portfolio_Value", "Holdings_Detail"):
        assert col in df.columns
    assert len(df) == len(bars_a)

    md = generate_dca_markdown_report(rep)
    assert "累積外部投入總本金（含手續費）" in md
    assert "XIRR" in md
