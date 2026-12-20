"""Pytest unit tests for Historical Portfolio Analytics & Attribution subsystem.

Covers all accounting and attribution invariants from 07_HISTORICAL_PORTFOLIO_ANALYTICS_SPEC.md:
1. Irregular historical DCA: TWR (unit NAV) invariance to cash flows vs. XIRR Timing Alpha.
2. Partial & full SELL with Moving Average Cost, fee/tax deduction, and exact PnL identity.
3. Explicit DIVIDEND accounting with unadjusted Close (zero dividend double-counting).
4. Multi-currency (USD stock in TWD portfolio) FX valuation.
5. Accounting guardrails: negative share inventory interception & insufficient cash interception.
6. `scipy.optimize.brentq` XIRR solver precision & NPV zero verification.
7. Calendar-year breakdown compounding & MDD peak-to-trough period detection.
8. Ledger JSON CRUD, CSV round-trip, default TW/US fee calculator, and Markdown report export.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from engines.portfolio_tracker import analyze_historical_portfolio, compute_xirr
from models.schemas import HistoricalLedgerEvent
from services.portfolio_store import (
    LedgerValidationError,
    add_ledger_event,
    apply_split_alignment,
    calculate_default_fee_and_tax,
    delete_ledger_event,
    delete_ledger_events,
    export_ledger_to_csv,
    import_ledger_from_csv,
    load_ledger,
    save_ledger,
    update_ledger_notes,
    validate_ledger_events,
)
from services.report_formatter import generate_historical_portfolio_markdown_report


def test_irregular_dca_twr_invariance_and_positive_timing_alpha() -> None:
    """Deploying larger capital at a market dip should yield XIRR > TWR (positive Timing Alpha)."""
    events = [
        HistoricalLedgerEvent(
            event_id="e1",
            date="2024-01-02",
            event_type="DEPOSIT",
            cash_amount=10000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="e2",
            date="2024-01-02",
            event_type="BUY",
            ticker="0050.TW",
            market="TW",
            shares=100.0,
            price=100.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        # Market dips 20% to 80; investor deploys 10x capital at the dip
        HistoricalLedgerEvent(
            event_id="e3",
            date="2024-07-02",
            event_type="DEPOSIT",
            cash_amount=80000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="e4",
            date="2024-07-02",
            event_type="BUY",
            ticker="0050.TW",
            market="TW",
            shares=1000.0,
            price=80.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
    ]
    prices = {
        "0050.TW": {
            "2024-01-02": 100.0,
            "2024-04-02": 90.0,
            "2024-07-02": 80.0,
            "2024-10-02": 95.0,
            "2025-01-02": 110.0,
        }
    }
    bm_prices = {
        "2024-01-02": 100.0,
        "2024-04-02": 102.0,
        "2024-07-02": 104.0,
        "2024-10-02": 106.0,
        "2025-01-02": 108.0,
    }

    report = analyze_historical_portfolio(
        events=events,
        benchmark_ticker="SPY",
        as_of_date="2025-01-02",
        price_histories=prices,
        benchmark_prices=bm_prices,
    )

    # Underlying asset went 100 -> 110 (+10%) with zero fees & 100% invested => Unit NAV = 1.10
    assert report.nav_series[-1].unit_nav == pytest.approx(1.10, abs=1e-4)
    assert report.twr_annualized == pytest.approx(0.10, abs=2e-3)
    # 1,100 shares * 110 = 121,000 on 90,000 net principal => +31,000 profit
    assert report.current_total_value_twd == pytest.approx(121000.0, abs=0.01)
    assert report.cumulative_net_principal_twd == pytest.approx(90000.0, abs=0.01)
    assert report.net_total_pnl_twd == pytest.approx(31000.0, abs=0.01)
    # XIRR must be far higher than TWR because bulk capital bought at 80 -> 110 in 6 months
    assert report.xirr_annualized is not None
    assert report.xirr_annualized > report.twr_annualized + 0.015
    assert "歷史加減碼時機優異" in report.attribution_diagnosis


def test_partial_sell_moving_average_cost_and_accounting_identity() -> None:
    """Verify Moving Average Cost realized/unrealized PnL and exact accounting identity."""
    events = [
        HistoricalLedgerEvent(
            event_id="d1",
            date="2024-01-10",
            event_type="DEPOSIT",
            cash_amount=30000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        # Lot 1: 100 shares @ 100 + fee 10 => cost 10,010
        HistoricalLedgerEvent(
            event_id="b1",
            date="2024-01-10",
            event_type="BUY",
            ticker="2330.TW",
            market="TW",
            shares=100.0,
            price=100.0,
            fee=10.0,
            tax=0.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        # Lot 2: 100 shares @ 120 + fee 10 => total cost 22,020 => avg cost = 110.10
        HistoricalLedgerEvent(
            event_id="b2",
            date="2024-03-10",
            event_type="BUY",
            ticker="2330.TW",
            market="TW",
            shares=100.0,
            price=120.0,
            fee=10.0,
            tax=0.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        # Partial Sell: 100 shares @ 150 - fee 20 - tax 45 = proceeds 14,935
        # Cost sold = 100 * 110.10 = 11,010 => Realized PnL = 3,925
        HistoricalLedgerEvent(
            event_id="s1",
            date="2024-06-10",
            event_type="SELL",
            ticker="2330.TW",
            market="TW",
            shares=100.0,
            price=150.0,
            fee=20.0,
            tax=45.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
    ]
    prices = {
        "2330.TW": {
            "2024-01-10": 100.0,
            "2024-03-10": 120.0,
            "2024-06-10": 150.0,
            "2024-12-31": 160.0,
        }
    }

    report = analyze_historical_portfolio(
        events=events,
        benchmark_ticker="0050.TW",
        as_of_date="2024-12-31",
        price_histories=prices,
        benchmark_prices={"2024-01-10": 100.0, "2024-12-31": 120.0},
    )

    assert len(report.asset_summaries) == 1
    pos = report.asset_summaries[0]
    assert pos.current_shares == pytest.approx(100.0)
    assert pos.avg_cost_local == pytest.approx(110.10, abs=1e-4)
    assert pos.realized_pnl_twd == pytest.approx(3925.0, abs=0.01)
    # Remaining 100 shares @ 160 = 16,000; cost basis = 11,010 => unrealized = 4,990
    assert pos.unrealized_pnl_twd == pytest.approx(4990.0, abs=0.01)
    assert report.total_fees_and_taxes_twd == pytest.approx(85.0, abs=0.01)

    # Exact accounting identity: Realized + Unrealized + Dividends == Net Total PnL
    assert (
        report.realized_pnl_twd + report.unrealized_pnl_twd + report.total_dividends_twd
    ) == pytest.approx(report.net_total_pnl_twd, abs=0.02)


def test_dividend_event_no_double_counting_and_no_principal_inflation() -> None:
    """Cash dividend must not inflate principal and must combine cleanly with unadjusted Close."""
    events = [
        HistoricalLedgerEvent(
            event_id="d1",
            date="2024-01-02",
            event_type="DEPOSIT",
            cash_amount=100000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="b1",
            date="2024-01-02",
            event_type="BUY",
            ticker="0056.TW",
            market="TW",
            shares=1000.0,
            price=100.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        # Ex-dividend: unadjusted Close drops from 100 -> 95, cash dividend of 5 * 1000 = 5,000 paid
        HistoricalLedgerEvent(
            event_id="div1",
            date="2024-07-02",
            event_type="DIVIDEND",
            ticker="0056.TW",
            market="TW",
            cash_amount=5000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
    ]
    # Strictly unadjusted Close prices (ex-div drop reflected in price)
    prices = {
        "0056.TW": {
            "2024-01-02": 100.0,
            "2024-07-01": 100.0,
            "2024-07-02": 95.0,
            "2024-12-31": 95.0,
        }
    }

    report = analyze_historical_portfolio(
        events=events,
        benchmark_ticker="0050.TW",
        as_of_date="2024-12-31",
        price_histories=prices,
        benchmark_prices={"2024-01-02": 100.0, "2024-12-31": 100.0},
    )

    # Stock MV = 95,000 + Cash Dividend = 5,000 => Total Value = 100,000 (0% total return, NO double-count!)
    assert report.cumulative_net_principal_twd == pytest.approx(100000.0, abs=0.01)
    assert report.current_cash_twd == pytest.approx(5000.0, abs=0.01)
    assert report.total_dividends_twd == pytest.approx(5000.0, abs=0.01)
    assert report.current_total_value_twd == pytest.approx(100000.0, abs=0.01)
    assert report.nav_series[-1].unit_nav == pytest.approx(1.0, abs=1e-6)
    assert report.net_total_pnl_twd == pytest.approx(0.0, abs=0.01)


def test_multicurrency_usd_stock_fx_conversion() -> None:
    """Verify USD stock valuation converts cleanly into TWD using daily USDTWD FX rates."""
    events = [
        HistoricalLedgerEvent(
            event_id="d1",
            date="2024-01-02",
            event_type="DEPOSIT",
            cash_amount=30000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        # Buy 10 shares of VOO @ $100 when USDTWD = 30.0 => cost 30,000 TWD
        HistoricalLedgerEvent(
            event_id="b1",
            date="2024-01-02",
            event_type="BUY",
            ticker="VOO",
            market="US",
            shares=10.0,
            price=100.0,
            currency="USD",
            fx_rate_to_twd=30.0,
        ),
    ]
    prices = {"VOO": {"2024-01-02": 100.0, "2024-12-31": 110.0}}
    # USD appreciates from 30.0 -> 32.0
    fx_rates = {"2024-01-02": 30.0, "2024-12-31": 32.0}

    report = analyze_historical_portfolio(
        events=events,
        benchmark_ticker="VOO",
        as_of_date="2024-12-31",
        price_histories=prices,
        fx_rates=fx_rates,
        benchmark_prices=prices["VOO"],
    )

    # 10 * 110 * 32 = 35,200 TWD => +5,200 TWD unrealized PnL
    assert report.current_total_value_twd == pytest.approx(35200.0, abs=0.01)
    assert report.unrealized_pnl_twd == pytest.approx(5200.0, abs=0.01)
    assert report.asset_summaries[0].market_value_twd == pytest.approx(35200.0, abs=0.01)


def test_negative_inventory_and_insufficient_cash_interception() -> None:
    """Ledger validator must block overselling shares and spending unavailable cash."""
    oversell_events = [
        HistoricalLedgerEvent(
            event_id="d1",
            date="2024-01-02",
            event_type="DEPOSIT",
            cash_amount=10000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="b1",
            date="2024-01-02",
            event_type="BUY",
            ticker="2330.TW",
            market="TW",
            shares=10.0,
            price=500.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="s1",
            date="2024-02-01",
            event_type="SELL",
            ticker="2330.TW",
            market="TW",
            shares=15.0,  # Exceeds 10 held shares
            price=600.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
    ]
    with pytest.raises(LedgerValidationError, match="負庫存攔截"):
        validate_ledger_events(oversell_events, allow_margin=False)

    no_cash_events = [
        HistoricalLedgerEvent(
            event_id="b1",
            date="2024-01-02",
            event_type="BUY",
            ticker="2330.TW",
            market="TW",
            shares=10.0,
            price=500.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
    ]
    with pytest.raises(LedgerValidationError, match="超過當下現金餘額"):
        validate_ledger_events(no_cash_events, allow_margin=False)

    # Margin mode allows negative cash
    validated_margin = validate_ledger_events(no_cash_events, allow_margin=True)
    assert len(validated_margin) == 1


def test_xirr_brentq_solver_precision() -> None:
    """Verify brentq XIRR precision against exact analytical IRR and multi-flow NPV=0."""
    # Exact 2-year 10% CAGR: -100000 -> +121000 over 730 days (2 * 365)
    xirr_simple = compute_xirr([("2023-01-01", -100000.0), ("2025-01-01", 121000.0)])
    assert xirr_simple is not None
    assert xirr_simple == pytest.approx(0.10, abs=5e-4)

    # Irregular multi-flow check: verify NPV(xirr) == 0 to < 1e-6
    flows = [
        ("2023-01-15", -50000.0),
        ("2023-05-20", -30000.0),
        ("2023-11-10", 15000.0),
        ("2024-04-05", -40000.0),
        ("2025-01-15", 138000.0),
    ]
    r = compute_xirr(flows)
    assert r is not None
    d0 = date.fromisoformat(flows[0][0])
    npv = sum(cf / ((1.0 + r) ** ((date.fromisoformat(d) - d0).days / 365.0)) for d, cf in flows)
    assert abs(npv) < 1e-6


def test_annual_breakdown_compounding_and_mdd_period() -> None:
    """Multi-year calendar breakdown should compound to total NAV and capture exact MDD window."""
    events = [
        HistoricalLedgerEvent(
            event_id="d1",
            date="2024-01-02",
            event_type="DEPOSIT",
            cash_amount=100000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="b1",
            date="2024-01-02",
            event_type="BUY",
            ticker="0050.TW",
            market="TW",
            shares=1000.0,
            price=100.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
    ]
    prices = {
        "0050.TW": {
            "2024-01-02": 100.0,
            "2024-06-03": 120.0,  # Peak
            "2024-09-02": 96.0,   # Trough: -20% from 120
            "2024-12-31": 110.0,  # Year 2024 ends +10%
            "2025-06-02": 132.0,  # Year 2025 ends +20% (total +32%)
        }
    }
    report = analyze_historical_portfolio(
        events=events,
        benchmark_ticker="0050.TW",
        as_of_date="2025-06-02",
        price_histories=prices,
        benchmark_prices=prices["0050.TW"],
    )

    assert report.portfolio_max_drawdown == pytest.approx(-0.20, abs=1e-4)
    assert report.max_drawdown_period == "2024-06-03 ~ 2024-09-02"
    assert len(report.annual_breakdown) == 2
    assert report.annual_breakdown[0].year == 2024
    assert report.annual_breakdown[0].annual_twr_pct == pytest.approx(0.10, abs=1e-4)
    assert report.annual_breakdown[1].year == 2025
    assert report.annual_breakdown[1].annual_twr_pct == pytest.approx(0.20, abs=1e-4)

    compounded = (1.0 + report.annual_breakdown[0].annual_twr_pct) * (
        1.0 + report.annual_breakdown[1].annual_twr_pct
    )
    assert compounded == pytest.approx(report.nav_series[-1].unit_nav, abs=1e-4)


def test_ledger_store_crud_csv_and_markdown_report(tmp_path: Path) -> None:
    """Test JSON persistence CRUD, CSV export/import round-trip, fee helper, and Markdown export."""
    ledger_file = tmp_path / "historical_ledger.json"

    ev_dep = HistoricalLedgerEvent(
        event_id="dep-1",
        date="2024-01-05",
        event_type="DEPOSIT",
        cash_amount=200000.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    ev_buy = HistoricalLedgerEvent(
        event_id="buy-1",
        date="2024-01-05",
        event_type="BUY",
        ticker="0050.TW",
        market="TW",
        shares=1000.0,
        price=135.0,
        fee=115.0,
        tax=0.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )

    save_ledger([ev_dep], ledger_path=ledger_file)
    loaded_after_add = add_ledger_event(
        ev_buy,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
    )
    assert len(loaded_after_add) == 2

    # CSV round-trip
    csv_text = export_ledger_to_csv(loaded_after_add)
    reimported = import_ledger_from_csv(csv_text, auto_fill_price=False, auto_fill_fx=False)
    assert len(reimported) == 2
    assert reimported[1].ticker == "0050.TW"
    assert reimported[1].shares == pytest.approx(1000.0)

    # TW ETF vs Stock default fee/tax check
    fee_etf, tax_etf = calculate_default_fee_and_tax("SELL", "TW", "0050.TW", 1000.0, 150.0)
    fee_stk, tax_stk = calculate_default_fee_and_tax("SELL", "TW", "2330.TW", 1000.0, 150.0)
    assert fee_etf == fee_stk and fee_etf > 0.0
    assert tax_etf == pytest.approx(150.0)  # 0.1% ETF tax
    assert tax_stk == pytest.approx(450.0)  # 0.3% stock tax

    # Markdown report generation
    report = analyze_historical_portfolio(
        events=loaded_after_add,
        benchmark_ticker="0050.TW",
        as_of_date="2024-06-05",
        price_histories={"0050.TW": {"2024-01-05": 135.0, "2024-06-05": 165.0}},
        benchmark_prices={"2024-01-05": 135.0, "2024-06-05": 165.0},
    )
    md = generate_historical_portfolio_markdown_report(report)
    assert "# 實際歷史投資績效分析與歸因結算報告" in md
    assert "0050.TW" in md
    assert "歷史年化 TWR" in md
    assert "歷史年化 XIRR" in md

    # Delete buy event cleanly
    after_del = delete_ledger_event("buy-1", ledger_path=ledger_file)
    assert len(after_del) == 1
    assert load_ledger(ledger_path=ledger_file)[0].event_id == "dep-1"


def test_amount_based_buy_sell_auto_shares_and_auto_deposit(tmp_path: Path) -> None:
    """Entering cash_amount with shares=0 should auto-derive shares and optionally add matching DEPOSIT."""
    ledger_file = tmp_path / "amount_ledger.json"

    # 1. BUY by amount (NT$10,000 at price 135.0) with TW integer-share rounding + auto_deposit
    buy_by_amt = HistoricalLedgerEvent(
        event_id="buy-amt-1",
        date="2024-02-01",
        event_type="BUY",
        ticker="0050.TW",
        market="TW",
        shares=0.0,
        price=135.0,
        cash_amount=10000.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    saved = add_ledger_event(
        buy_by_amt,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        round_shares_to_int=True,
        auto_deposit_for_buy=True,
    )
    # Should have created matching DEPOSIT of exact shortfall 9,990 + BUY (floor(10000 / 135) = 74 shares)
    assert len(saved) == 2
    assert saved[0].event_type == "DEPOSIT"
    assert saved[0].cash_amount == pytest.approx(74.0 * 135.0, abs=0.01)
    assert saved[1].event_type == "BUY"
    assert saved[1].shares == pytest.approx(74.0)
    assert saved[1].cash_amount == 0.0

    # 2. SELL by amount (NT$5,400 at price 150.0 => 36 shares)
    sell_by_amt = HistoricalLedgerEvent(
        event_id="sell-amt-1",
        date="2024-06-01",
        event_type="SELL",
        ticker="0050.TW",
        market="TW",
        shares=0.0,
        price=150.0,
        cash_amount=5400.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    saved2 = add_ledger_event(
        sell_by_amt,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        round_shares_to_int=True,
    )
    assert len(saved2) == 3
    assert saved2[2].shares == pytest.approx(36.0)

    # 3. CSV import with BUY by amount + auto_deposit_for_buy=True (US fractional shares)
    csv_payload = (
        "date,event_type,ticker,market,shares,price,cash_amount,fee,tax,currency,fx_rate_to_twd,note\n"
        "2024-03-01,BUY,VOO,US,0,500,1250,0,0,USD,31.5,定額買入\n"
    )
    imported = import_ledger_from_csv(
        csv_payload,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    assert len(imported) == 2
    assert imported[0].event_type == "DEPOSIT"
    assert imported[0].cash_amount == pytest.approx(1250.0)
    assert imported[1].event_type == "BUY"
    assert imported[1].shares == pytest.approx(2.5)


def test_yuanta_securities_tw_and_us_fee_rules(tmp_path: Path) -> None:
    """Verify Yuanta Securities (元大證券) TW & US standard and DCA fee/tax rules."""
    # TW Standard: odd lot min NT$1, board lot min NT$20, 0.1425% * 0.6
    fee_tw_odd, tax_tw_odd = calculate_default_fee_and_tax("BUY", "TW", "0050.TW", 5.0, 100.0, fee_profile="YUANTA_STANDARD")
    assert fee_tw_odd == 1.0 and tax_tw_odd == 0.0

    fee_tw_board, _ = calculate_default_fee_and_tax("BUY", "TW", "2330.TW", 1000.0, 10.0, fee_profile="YUANTA_STANDARD")
    assert fee_tw_board == 20.0  # 10,000 * 0.001425 * 0.6 = 8.55 -> min NT$20 for board lot

    fee_tw_dca, _ = calculate_default_fee_and_tax("BUY", "TW", "0050.TW", 100.0, 150.0, fee_profile="YUANTA_DCA")
    assert fee_tw_dca == 1.0  # Flat NT$1 for Yuanta TW DCA

    # US Standard (複委託電子單): 0.1%, min US$1.00 for both BUY and SELL
    fee_us_small, tax_us_small = calculate_default_fee_and_tax("BUY", "US", "VOO", 1.0, 500.0, fee_profile="YUANTA_STANDARD")
    assert fee_us_small == pytest.approx(1.0) and tax_us_small == 0.0

    fee_us_large, _ = calculate_default_fee_and_tax("SELL", "US", "VOO", 10.0, 500.0, fee_profile="YUANTA_STANDARD")
    assert fee_us_large == pytest.approx(5.0)  # 5,000 * 0.001 = $5.00

    # US DCA (定期定額 / 日日扣): BUY 0.1% capped at US$1.00; SELL stays 0.1% min US$1.00
    fee_us_dca_small, _ = calculate_default_fee_and_tax("BUY", "US", "VOO", 1.0, 300.0, fee_profile="YUANTA_DCA")
    assert fee_us_dca_small == pytest.approx(0.30)
    fee_us_dca_cap, _ = calculate_default_fee_and_tax("BUY", "US", "VOO", 10.0, 500.0, fee_profile="YUANTA_DCA")
    assert fee_us_dca_cap == pytest.approx(1.00)
    fee_us_dca_sell, _ = calculate_default_fee_and_tax("SELL", "US", "VOO", 10.0, 500.0, fee_profile="YUANTA_DCA")
    assert fee_us_dca_sell == pytest.approx(5.00)

    # Amount-based US BUY with Yuanta Standard fee auto-deducted from budget
    ledger_file = tmp_path / "yuanta_us.json"
    us_buy = HistoricalLedgerEvent(
        event_id="us-amt-1",
        date="2024-04-01",
        event_type="BUY",
        ticker="VOO",
        market="US",
        shares=0.0,
        price=500.0,
        cash_amount=501.0,
        currency="USD",
        fx_rate_to_twd=32.0,
    )
    saved = add_ledger_event(
        us_buy,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=True,
        fee_profile="YUANTA_STANDARD",
        auto_deposit_for_buy=True,
    )
    assert saved[1].fee == pytest.approx(1.0)
    assert saved[1].shares == pytest.approx(1.0)
    assert saved[0].cash_amount == pytest.approx(501.0)


def test_known_shares_and_total_cash_back_calculates_exact_price_and_fee(tmp_path: Path) -> None:
    """When shares > 0, cash_amount > 0 (fee-inclusive), and price == 0, derive exact price & fee."""
    ledger_file = tmp_path / "known_shares_amount.json"

    # Reproduces user scenario: 2357.TW, 2000 shares, total spent 462,000 TWD (incl. Yuanta 6折 fee), price forgot
    ev_buy = HistoricalLedgerEvent(
        event_id="buy-2357",
        date="2020-01-19",
        event_type="BUY",
        ticker="2357.TW",
        market="TW",
        shares=2000.0,
        price=0.0,
        cash_amount=462000.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    saved = add_ledger_event(
        ev_buy,
        ledger_path=ledger_file,
        auto_fill_price=True,  # Must NOT override with historical Close when cash_amount is provided!
        auto_fill_fx=True,
        auto_fill_fees=True,
        fee_profile="YUANTA_STANDARD",
        auto_deposit_for_buy=True,
    )
    assert len(saved) == 2
    dep_ev, buy_ev = saved[0], saved[1]
    assert dep_ev.event_type == "DEPOSIT"
    assert dep_ev.cash_amount == pytest.approx(462000.0, abs=0.01)
    assert buy_ev.shares == pytest.approx(2000.0)
    assert buy_ev.fee == pytest.approx(394.0)
    assert buy_ev.price == pytest.approx((462000.0 - 394.0) / 2000.0, abs=1e-4)
    assert buy_ev.shares * buy_ev.price + buy_ev.fee == pytest.approx(462000.0, abs=0.01)
    assert buy_ev.cash_amount == 0.0

    # Matching SELL scenario: sold 1000 shares, net received 250,000 TWD, forgot price
    ev_sell = HistoricalLedgerEvent(
        event_id="sell-2357",
        date="2021-06-01",
        event_type="SELL",
        ticker="2357.TW",
        market="TW",
        shares=1000.0,
        price=0.0,
        cash_amount=250000.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    saved2 = add_ledger_event(
        ev_sell,
        ledger_path=ledger_file,
        auto_fill_price=True,
        auto_fill_fx=True,
        auto_fill_fees=True,
        fee_profile="YUANTA_STANDARD",
    )
    sell_ev = saved2[2]
    assert sell_ev.shares == pytest.approx(1000.0)
    assert sell_ev.fee > 0.0 and sell_ev.tax > 0.0
    assert sell_ev.shares * sell_ev.price - sell_ev.fee - sell_ev.tax == pytest.approx(250000.0, abs=0.01)
    assert sell_ev.cash_amount == 0.0


def test_ledger_ticker_name_autofill_and_csv_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Events with a ticker should auto-populate stock name and preserve it in CSV export/import."""
    import services.portfolio_store as store_mod

    monkeypatch.setattr(store_mod, "lookup_ticker_name", lambda t, m: "華碩" if t == "2357.TW" else t)

    ledger_file = tmp_path / "named_ledger.json"
    ev_buy = HistoricalLedgerEvent(
        event_id="buy-asus",
        date="2020-01-19",
        event_type="BUY",
        ticker="2357",
        market="TW",
        shares=2000.0,
        price=0.0,
        cash_amount=462000.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    saved = add_ledger_event(
        ev_buy,
        ledger_path=ledger_file,
        auto_fill_price=True,
        auto_fill_fx=True,
        auto_fill_fees=True,
        auto_deposit_for_buy=True,
    )
    assert saved[0].event_type == "DEPOSIT" and saved[0].name is None
    assert "2357.TW (華碩)" in (saved[0].note or "")
    assert saved[1].ticker == "2357.TW"
    assert saved[1].name == "華碩"
    assert (saved[1].note or "").startswith("買入 2357.TW (華碩)，投入 NT$462,000")

    # Dividend & Sell default notes when note is omitted
    ev_div = HistoricalLedgerEvent(
        event_id="div-asus",
        date="2020-07-23",
        event_type="DIVIDEND",
        ticker="2357.TW",
        market="TW",
        cash_amount=27399.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    saved_div = add_ledger_event(
        ev_div,
        ledger_path=ledger_file,
        auto_fill_price=True,
        auto_fill_fx=True,
        auto_fill_fees=True,
    )
    assert saved_div[2].note == "2357.TW (華碩) 現金股息入帳，實領 NT$27,399"

    csv_text = export_ledger_to_csv(saved)
    assert "name" in csv_text.splitlines()[0]
    assert "華碩" in csv_text

    reimported = import_ledger_from_csv(csv_text, auto_fill_price=False, auto_fill_fx=False, auto_fill_fees=False)
    assert reimported[1].name == "華碩"


def test_batch_delete_ledger_events_atomic_validation(tmp_path: Path) -> None:
    """Batch delete must validate post-deletion accounting integrity before persisting."""
    ledger_file = tmp_path / "batch_del.json"
    events = [
        HistoricalLedgerEvent(
            event_id="dep-1",
            date="2024-01-02",
            event_type="DEPOSIT",
            cash_amount=100000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="buy-1",
            date="2024-01-02",
            event_type="BUY",
            ticker="0050.TW",
            market="TW",
            shares=500.0,
            price=135.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        HistoricalLedgerEvent(
            event_id="sell-1",
            date="2024-06-02",
            event_type="SELL",
            ticker="0050.TW",
            market="TW",
            shares=500.0,
            price=160.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
    ]
    save_ledger(events, ledger_path=ledger_file)

    # Deleting only BUY while SELL remains must fail validation and leave file untouched
    with pytest.raises(LedgerValidationError, match="負庫存攔截"):
        delete_ledger_events(["buy-1"], ledger_path=ledger_file)
    assert len(load_ledger(ledger_path=ledger_file)) == 3

    # Deleting BUY + SELL together succeeds cleanly
    remaining = delete_ledger_events(["buy-1", "sell-1"], ledger_path=ledger_file)
    assert [e.event_id for e in remaining] == ["dep-1"]

    # Deleting all remaining records (select-all) succeeds cleanly
    empty = delete_ledger_events(["dep-1"], ledger_path=ledger_file)
    assert empty == []


def test_update_ledger_notes_only_modifies_note_field(tmp_path: Path) -> None:
    """Editing notes must persist custom text without modifying any accounting numbers."""
    ledger_file = tmp_path / "notes.json"
    ev = HistoricalLedgerEvent(
        event_id="dep-1",
        date="2024-01-02",
        event_type="DEPOSIT",
        cash_amount=50000.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
        note="原始備註",
    )
    save_ledger([ev], ledger_path=ledger_file)

    updated = update_ledger_notes({"dep-1": "年終獎金投入"}, ledger_path=ledger_file)
    assert updated[0].note == "年終獎金投入"
    assert updated[0].cash_amount == pytest.approx(50000.0)

    cleared = update_ledger_notes({"dep-1": "   "}, ledger_path=ledger_file)
    assert cleared[0].note is None


def test_us_stock_buy_with_twd_amount_converts_to_usd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Buying US stock with TWD budget (e.g. NT$204,800 @ 31.8078) must convert to USD cleanly."""
    import services.portfolio_store as store_mod

    monkeypatch.setattr(store_mod, "get_fx_rate_to_twd", lambda **kwargs: 31.8078)
    monkeypatch.setattr(store_mod, "lookup_ticker_name", lambda t, m: "Big Lots Inc." if t == "BIG" else t)

    # Way 1: currency="USD" with cash_amount_is_twd=True
    ledger_1 = tmp_path / "us_twd_1.json"
    ev_1 = HistoricalLedgerEvent(
        event_id="buy-big-1",
        date="2023-09-01",
        event_type="BUY",
        ticker="BIG",
        market="US",
        shares=1000.0,
        price=0.0,
        cash_amount=204800.0,
        currency="USD",
        fx_rate_to_twd=1.0,
    )
    saved_1 = add_ledger_event(
        ev_1,
        ledger_path=ledger_1,
        auto_fill_price=True,
        auto_fill_fx=True,
        auto_fill_fees=True,
        fee_profile="YUANTA_STANDARD",
        auto_deposit_for_buy=True,
        cash_amount_is_twd=True,
    )
    dep_1, buy_1 = saved_1[0], saved_1[1]
    expected_usd = round(204800.0 / 31.8078, 4)  # 6438.6723 USD
    assert dep_1.currency == "USD"
    assert dep_1.fx_rate_to_twd == pytest.approx(31.8078)
    assert dep_1.cash_amount == pytest.approx(expected_usd, abs=0.01)
    assert buy_1.currency == "USD"
    assert buy_1.fee == pytest.approx(6.43, abs=0.02)
    assert buy_1.shares * buy_1.price + buy_1.fee == pytest.approx(expected_usd, abs=0.1)
    # TWD equivalent of deposit == 204,800 and BUY note records TWD invested amount
    assert dep_1.cash_amount * dep_1.fx_rate_to_twd == pytest.approx(204800.0, abs=1.0)
    assert "投入 NT$204,800" in (buy_1.note or "")
    assert "買入 BIG (Big Lots Inc.)" in (buy_1.note or "")

    # Way 2: currency="TWD" directly on a US stock event auto-converts to USD even without flag
    ledger_2 = tmp_path / "us_twd_2.json"
    ev_2 = HistoricalLedgerEvent(
        event_id="buy-big-2",
        date="2023-09-01",
        event_type="BUY",
        ticker="BIG",
        market="US",
        shares=1000.0,
        price=0.0,
        cash_amount=204800.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    saved_2 = add_ledger_event(
        ev_2,
        ledger_path=ledger_2,
        auto_fill_price=True,
        auto_fill_fx=True,
        auto_fill_fees=True,
        fee_profile="YUANTA_STANDARD",
        auto_deposit_for_buy=True,
    )
    assert saved_2[0].currency == "USD"
    assert saved_2[0].cash_amount == pytest.approx(expected_usd, abs=0.01)
    assert saved_2[1].currency == "USD"
    assert saved_2[1].price == pytest.approx(buy_1.price, abs=1e-4)


def test_dynamic_out_of_order_auto_deposit_reconciliation(tmp_path: Path) -> None:
    """Out-of-order entries must dynamically recalculate shortfall DEPOSITs chronologically."""
    ledger_file = tmp_path / "dynamic_dep.json"

    # 1. Enter 2023 BUY (800,000) FIRST -> needs full 800,000 DEPOSIT
    buy_2023 = HistoricalLedgerEvent(
        event_id="buy-2023",
        date="2023-06-20",
        event_type="BUY",
        ticker="1558.TW",
        market="TW",
        shares=8000.0,
        price=100.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    res1 = add_ledger_event(
        buy_2023,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    deps1 = [e for e in res1 if e.event_type == "DEPOSIT"]
    assert len(deps1) == 1 and deps1[0].cash_amount == pytest.approx(800000.0)

    # 2. Enter earlier 2020 BUY (462,000) out of order
    buy_2020 = HistoricalLedgerEvent(
        event_id="buy-2020",
        date="2020-01-19",
        event_type="BUY",
        ticker="2357.TW",
        market="TW",
        shares=2000.0,
        price=231.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    res2 = add_ledger_event(
        buy_2020,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    deps2 = [e for e in res2 if e.event_type == "DEPOSIT"]
    assert [d.cash_amount for d in deps2] == pytest.approx([462000.0, 800000.0])

    # 3. Enter 2021 SELL of 2357.TW (+750,000 cash) out of order
    #    -> 2023 DEPOSIT must dynamically shrink from 800,000 to 50,000!
    sell_2021 = HistoricalLedgerEvent(
        event_id="sell-2021",
        date="2021-07-15",
        event_type="SELL",
        ticker="2357.TW",
        market="TW",
        shares=2000.0,
        price=375.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    res3 = add_ledger_event(
        sell_2021,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    deps3 = [e for e in res3 if e.event_type == "DEPOSIT"]
    assert [(d.date, d.cash_amount) for d in deps3] == [
        ("2020-01-19", pytest.approx(462000.0)),
        ("2023-06-20", pytest.approx(50000.0)),
    ]

    # 4. Enter 2021-07-30 BUY (300,000) -> funded completely by 750,000 cash (NO new deposit!),
    #    leaving 450,000 cash -> 2023 DEPOSIT dynamically updates to 350,000!
    buy_2021 = HistoricalLedgerEvent(
        event_id="buy-2021",
        date="2021-07-30",
        event_type="BUY",
        ticker="1565.TWO",
        market="TW",
        shares=1000.0,
        price=300.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    res4 = add_ledger_event(
        buy_2021,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    deps4 = [e for e in res4 if e.event_type == "DEPOSIT"]
    assert [(d.date, d.cash_amount) for d in deps4] == [
        ("2020-01-19", pytest.approx(462000.0)),
        ("2023-06-20", pytest.approx(350000.0)),
    ]

    # 5. Delete 2021-07-30 BUY -> 2023 DEPOSIT dynamically shrinks back to 50,000!
    res5 = delete_ledger_events(["buy-2021"], ledger_path=ledger_file)
    deps5 = [e for e in res5 if e.event_type == "DEPOSIT"]
    assert [(d.date, d.cash_amount) for d in deps5] == [
        ("2020-01-19", pytest.approx(462000.0)),
        ("2023-06-20", pytest.approx(50000.0)),
    ]


def test_dividend_shares_dynamically_recalculated_chronologically(tmp_path: Path) -> None:
    """DIVIDEND must ignore manual shares input and dynamically track cumulative held shares at that date."""
    ledger_file = tmp_path / "div_shares.json"

    # 1. Buy 2000 shares on 2020-01-19
    add_ledger_event(
        HistoricalLedgerEvent(
            event_id="b1",
            date="2020-01-19",
            event_type="BUY",
            ticker="2357.TW",
            market="TW",
            shares=2000.0,
            price=230.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )

    # 2. Record DIVIDEND on 2020-07-23 with bogus manual shares=999 -> must be ignored & set to 2000!
    res1 = add_ledger_event(
        HistoricalLedgerEvent(
            event_id="div1",
            date="2020-07-23",
            event_type="DIVIDEND",
            ticker="2357.TW",
            market="TW",
            shares=999.0,
            cash_amount=27399.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    div_ev1 = next(e for e in res1 if e.event_id == "div1")
    assert div_ev1.shares == pytest.approx(2000.0)

    # 3. Insert an earlier BUY of 1000 shares on 2020-03-01 out of order -> div1.shares updates to 3000!
    res2 = add_ledger_event(
        HistoricalLedgerEvent(
            event_id="b2",
            date="2020-03-01",
            event_type="BUY",
            ticker="2357.TW",
            market="TW",
            shares=1000.0,
            price=200.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    div_ev2 = next(e for e in res2 if e.event_id == "div1")
    assert div_ev2.shares == pytest.approx(3000.0)

    # 4. Delete the 2020-03-01 BUY -> div1.shares dynamically reverts to 2000!
    res3 = delete_ledger_events(["b2"], ledger_path=ledger_file)
    div_ev3 = next(e for e in res3 if e.event_id == "div1")
    assert div_ev3.shares == pytest.approx(2000.0)


def test_split_mismatch_detection_and_one_click_alignment(tmp_path: Path) -> None:
    """Detect pre-split ledger records against post-split yfinance Close and align cleanly."""
    ledger_file = tmp_path / "split_align.json"

    # Pre-split CONY entry (520 shares @ $16.56) before 2025-12-02 1-for-10 reverse split (0.1)
    events = [
        HistoricalLedgerEvent(
            event_id="dep-cony",
            date="2024-11-22",
            event_type="DEPOSIT",
            cash_amount=8611.2,
            currency="USD",
            fx_rate_to_twd=32.5,
        ),
        HistoricalLedgerEvent(
            event_id="buy-cony",
            date="2024-11-22",
            event_type="BUY",
            ticker="CONY",
            market="US",
            shares=520.0,
            price=16.56,
            currency="USD",
            fx_rate_to_twd=32.5,
        ),
    ]
    save_ledger(events, ledger_path=ledger_file)

    # yfinance prices are already split-adjusted (10x higher for 1-for-10 reverse split)
    prices = {"CONY": {"2024-11-22": 165.60, "2026-01-05": 150.00}}
    splits = {"CONY": {"2025-12-02": 0.1}}
    fx = {"2024-11-22": 32.5, "2026-01-05": 32.5}

    report_before = analyze_historical_portfolio(
        events=events,
        benchmark_ticker="VOO",
        as_of_date="2026-01-05",
        price_histories=prices,
        split_histories=splits,
        fx_rates=fx,
        benchmark_prices={"2024-11-22": 500.0, "2026-01-05": 550.0},
    )
    assert len(report_before.split_mismatch_alerts) == 1
    alert = report_before.split_mismatch_alerts[0]
    assert alert.detected_split_ratio == pytest.approx(0.1)
    assert alert.suggested_shares == pytest.approx(52.0)
    assert alert.suggested_price == pytest.approx(165.60)

    # Apply one-click alignment -> total cost unchanged, zero alerts afterwards!
    aligned = apply_split_alignment(report_before.split_mismatch_alerts, ledger_path=ledger_file)
    buy_aligned = next(e for e in aligned if e.event_id == "buy-cony")
    assert buy_aligned.shares == pytest.approx(52.0)
    assert buy_aligned.price == pytest.approx(165.60)
    assert buy_aligned.shares * buy_aligned.price == pytest.approx(520.0 * 16.56, abs=0.01)

    report_after = analyze_historical_portfolio(
        events=aligned,
        benchmark_ticker="VOO",
        as_of_date="2026-01-05",
        price_histories=prices,
        split_histories=splits,
        fx_rates=fx,
        benchmark_prices={"2024-11-22": 500.0, "2026-01-05": 550.0},
    )
    assert report_after.split_mismatch_alerts == []
    # Exact valuation: 52 * 150 * 32.5 = 253,500 TWD
    assert report_after.current_total_value_twd == pytest.approx(52.0 * 150.0 * 32.5, abs=0.01)


def test_us_dividend_net_input_back_calculates_gross_and_30pct_tax(tmp_path: Path) -> None:
    """Entering net US dividend received (e.g. US$4,228.18) should back-calculate gross & 30% withholding tax."""
    ledger_file = tmp_path / "us_div_grossup.json"
    ev_div = HistoricalLedgerEvent(
        event_id="div-cony-1",
        date="2025-01-15",
        event_type="DIVIDEND",
        ticker="CONY",
        name="YieldMax COIN Option Income Str",
        market="US",
        cash_amount=4228.18,
        currency="USD",
        fx_rate_to_twd=32.4170,
    )
    saved = add_ledger_event(
        ev_div,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=True,
    )
    d = saved[0]
    # Gross = 4228.18 / 0.7 = 6040.26, Tax = 1812.08, Net = 6040.26 - 1812.08 = 4228.18!
    assert d.cash_amount == pytest.approx(6040.26, abs=0.01)
    assert d.tax == pytest.approx(1812.08, abs=0.01)
    assert (d.cash_amount - d.tax) == pytest.approx(4228.18, abs=0.01)
    assert "實領 NT$137,065" in (d.note or "")
    assert "反推預扣稅 30% US$1,812.08" in (d.note or "")


def test_sell_by_net_amount_back_calculates_gross_shares_and_fee(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SELL with shares=0 and net TWD cash_amount must gross up fee so net proceeds == entered amount."""
    import services.portfolio_store as store_mod

    monkeypatch.setattr(store_mod, "get_fx_rate_to_twd", lambda **kwargs: 33.1858)
    monkeypatch.setattr(store_mod, "lookup_ticker_name", lambda t, m: "YieldMax COIN" if t == "CONY" else t)

    ledger_file = tmp_path / "sell_net.json"
    # Pre-seed enough shares
    save_ledger(
        [
            HistoricalLedgerEvent(
                event_id="dep-0",
                date="2024-11-22",
                event_type="DEPOSIT",
                cash_amount=50000.0,
                currency="USD",
                fx_rate_to_twd=32.5,
            ),
            HistoricalLedgerEvent(
                event_id="buy-0",
                date="2024-11-22",
                event_type="BUY",
                ticker="CONY",
                market="US",
                shares=500.0,
                price=80.0,
                currency="USD",
                fx_rate_to_twd=32.5,
            ),
        ],
        ledger_path=ledger_file,
    )

    ev_sell = HistoricalLedgerEvent(
        event_id="sell-cony-1",
        date="2025-03-01",
        event_type="SELL",
        ticker="CONY",
        market="US",
        shares=0.0,
        price=76.70,
        cash_amount=1108886.0,
        currency="USD",
        fx_rate_to_twd=1.0,
    )
    saved = add_ledger_event(
        ev_sell,
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=True,
        auto_fill_fees=True,
        fee_profile="YUANTA_STANDARD",
        cash_amount_is_twd=True,
    )
    s = next(e for e in saved if e.event_id == "sell-cony-1")
    net_usd = s.shares * s.price - s.fee - s.tax
    assert net_usd * s.fx_rate_to_twd == pytest.approx(1108886.0, abs=1.0)
    assert "實拿 NT$1,108,886" in (s.note or "")


def test_full_sell_with_4_decimal_ui_rounding_tolerance(tmp_path: Path) -> None:
    """Selling 47.3156 when holding 47.315583 (4-decimal UI rounding) must cleanly close out to 0."""
    ledger_file = tmp_path / "msty_rounding.json"
    events = [
        HistoricalLedgerEvent(
            event_id="dep-msty",
            date="2025-01-10",
            event_type="DEPOSIT",
            cash_amount=2000.0,
            currency="USD",
            fx_rate_to_twd=32.5,
        ),
        HistoricalLedgerEvent(
            event_id="buy-msty",
            date="2025-01-10",
            event_type="BUY",
            ticker="MSTY",
            market="US",
            shares=47.315583,
            price=30.0,
            currency="USD",
            fx_rate_to_twd=32.5,
        ),
        HistoricalLedgerEvent(
            event_id="sell-msty",
            date="2025-10-16",
            event_type="SELL",
            ticker="MSTY",
            market="US",
            shares=47.3156,  # User typed 4-decimal rounded figure from UI
            price=25.0,
            currency="USD",
            fx_rate_to_twd=32.0,
        ),
    ]
    saved = save_ledger(events, ledger_path=ledger_file, validate=True)
    assert len(saved) == 3

    report = analyze_historical_portfolio(
        events=saved,
        benchmark_ticker="VOO",
        as_of_date="2025-10-20",
        price_histories={"MSTY": {"2025-01-10": 30.0, "2025-10-16": 25.0, "2025-10-20": 25.0}},
        fx_rates={"2025-01-10": 32.5, "2025-10-16": 32.0, "2025-10-20": 32.0},
        benchmark_prices={"2025-01-10": 500.0, "2025-10-20": 520.0},
    )
    assert report.asset_summaries[0].current_shares == 0.0


def test_income_event_counts_as_return_not_principal_and_offsets_buys(tmp_path: Path) -> None:
    """INCOME (tax refund / interest) must increase cash & return without inflating external principal."""
    ledger_file = tmp_path / "income_test.json"
    add_ledger_event(
        HistoricalLedgerEvent(
            event_id="b1",
            date="2025-01-02",
            event_type="BUY",
            ticker="0050.TW",
            market="TW",
            shares=1000.0,
            price=100.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    # Receive NT$20,000 tax refund (INCOME)
    add_ledger_event(
        HistoricalLedgerEvent(
            event_id="inc1",
            date="2025-04-23",
            event_type="INCOME",
            cash_amount=20000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
            note="CONY退稅",
        ),
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )
    # Buy NT$50,000 more -> should only auto-deposit shortfall NT$30,000!
    final_evs = add_ledger_event(
        HistoricalLedgerEvent(
            event_id="b2",
            date="2025-05-01",
            event_type="BUY",
            ticker="0050.TW",
            market="TW",
            shares=500.0,
            price=100.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
        ),
        ledger_path=ledger_file,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )

    report = analyze_historical_portfolio(
        events=final_evs,
        benchmark_ticker="0050.TW",
        as_of_date="2025-12-31",
        price_histories={"0050.TW": {"2025-01-02": 100.0, "2025-05-01": 100.0, "2025-12-31": 100.0}},
        benchmark_prices={"2025-01-02": 100.0, "2025-12-31": 100.0},
    )
    # External principal = 100,000 + 30,000 = 130,000 (NOT 150,000!)
    assert report.cumulative_net_principal_twd == pytest.approx(130000.0, abs=0.01)
    assert report.current_total_value_twd == pytest.approx(150000.0, abs=0.01)
    assert report.net_total_pnl_twd == pytest.approx(20000.0, abs=0.01)
    assert report.total_dividends_twd == pytest.approx(20000.0, abs=0.01)
    assert (
        report.realized_pnl_twd + report.unrealized_pnl_twd + report.total_dividends_twd
    ) == pytest.approx(report.net_total_pnl_twd, abs=0.02)














