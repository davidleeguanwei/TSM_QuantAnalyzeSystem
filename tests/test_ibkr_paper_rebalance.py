"""Offline unit tests for IBKR Paper Trading automation SOP & Paper ledger isolation."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from engines.regime_filter import MarketRegimeState
from models.schemas import QuantCheckResult
from scripts.ibkr_paper_rebalance import (
    PaperPositionState,
    PaperRebalanceState,
    _record_plan_execution_to_ledger_and_state,
    assert_paper_account_safe,
    attach_ai_shadow_notes_to_plan,
    build_paper_rebalance_plan,
    check_watchlist_health_and_rotation,
)
from services.portfolio_store import DEFAULT_LEDGER_PATH, PAPER_LEDGER_PATH, load_ledger


def _make_quant(ticker: str, passed: bool = True, score: float = 75.0, ewma_vol: float = 0.25) -> QuantCheckResult:
    return QuantCheckResult(
        ticker=ticker,
        market="US",
        sample_days=250,
        mean_log_return=0.001,
        annualized_log_return=0.25,
        annualized_volatility=ewma_vol,
        ewma_volatility=ewma_vol,
        sharpe_ratio=1.2,
        t_statistic=3.2,
        p_value=0.001,
        hac_p_value=0.002,
        is_statistically_submartingale=passed,
        max_drawdown=-0.08,
        downside_deviation=0.12,
        quant_score=score,
        judgment_summary="PASS" if passed else "FAIL",
    )


def _bull_regime() -> MarketRegimeState:
    return MarketRegimeState(
        market="US",
        benchmark_ticker="SPY",
        as_of_date="2026-01-05",
        regime="BULL",
        risk_multiplier=1.0,
        latest_close=600.0,
        ma200=550.0,
        ma200_slope_20d=0.01,
        excess_mom_12m=0.15,
        vol_20d_ann=0.14,
        close_vs_ma200_pct=0.09,
        explanation="Bullish trend above MA200",
    )


def test_paper_account_safety_locks():
    # Valid Paper accounts & Paper ports
    assert_paper_account_safe(port=4002, account_id="DUR450656")
    assert_paper_account_safe(port=7497, account_id="DU1234567")

    # Live account must be rejected even on Paper port
    with pytest.raises(RuntimeError, match="安全鎖攔截"):
        assert_paper_account_safe(port=4002, account_id="U22199982")

    # Live ports (7496 / 4001) must be rejected even with DU account
    with pytest.raises(RuntimeError, match="安全鎖攔截"):
        assert_paper_account_safe(port=7496, account_id="DUR450656")
    with pytest.raises(RuntimeError, match="安全鎖攔截"):
        assert_paper_account_safe(port=4001, account_id="DUR450656")


def test_monthly_watchlist_health_check_and_rotation(tmp_path: Path):
    report_path = tmp_path / "top100.json"
    report_path.write_text(
        json.dumps(
            {
                "markets": {
                    "US": {
                        "top_portfolios": [
                            {"status": "GREEN", "tickers": ["JNJ", "LRCX", "MU", "GEV"]},
                            {"status": "GREEN", "tickers": ["AAPL", "MSFT", "NVDA"]},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    action_keep, wl_keep = check_watchlist_health_and_rotation(["MSFT", "AAPL", "NVDA"], report_path)
    assert action_keep == "KEEP_STILL_GREEN"
    assert set(wl_keep) == {"AAPL", "MSFT", "NVDA"}

    action_rot, wl_rot = check_watchlist_health_and_rotation(["OLD1", "OLD2"], report_path)
    assert action_rot == "ROTATED_TO_BEST_GREEN"
    assert wl_rot == ["JNJ", "LRCX", "MU", "GEV"]


def test_t0_entry_daily_topup_safety_valve_and_stop_rule(tmp_path: Path):
    # Day 1 (T0 = Jan 5): Only 1 ticker (JNJ) passes -> buys JNJ at 25% cap, does NOT stop scanning
    state0 = PaperRebalanceState()
    q_day1 = [
        _make_quant("JNJ", passed=True, score=82.0, ewma_vol=0.20),
        _make_quant("LRCX", passed=False, score=55.0, ewma_vol=0.30),
        _make_quant("MU", passed=True, score=58.0, ewma_vol=0.30),  # < 60 threshold
    ]
    prices = {"JNJ": 200.0, "LRCX": 100.0, "MU": 150.0}
    plan1 = build_paper_rebalance_plan(
        run_date=date(2026, 1, 5),
        state=state0,
        active_watchlist=["JNJ", "LRCX", "MU"],
        quant_results=q_day1,
        latest_prices_usd=prices,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        monthly_budget_twd=50000.0,
        watchlist_review_action_override="KEEP_STILL_GREEN",
    )
    assert plan1.fresh_deposit_twd == 50000.0
    assert abs(plan1.fresh_deposit_usd - 1562.50) < 0.05
    buy_orders1 = [o for o in plan1.orders if o.action == "BUY_NEW"]
    assert len(buy_orders1) == 1
    assert buy_orders1[0].ticker == "JNJ"
    # 25% cap of 1562.50 = 390.625
    assert abs(buy_orders1[0].est_notional_usd - 390.62) < 1.0
    assert plan1.scan_stopped_after is False

    # Persist Day 1 execution into isolated temp ledger & state
    paper_ledger = tmp_path / "paper_ledger.json"
    state_file = tmp_path / "paper_state.json"
    state1 = _record_plan_execution_to_ledger_and_state(
        plan=plan1,
        state=state0,
        executed_fills={("BUY_NEW", "JNJ"): (buy_orders1[0].shares, 200.0, 1.0)},
        ledger_path=paper_ledger,
        state_path=state_file,
    )
    assert state1.period_scan_stopped is False
    assert "JNJ" in state1.positions

    # Day 2 (Jan 8): LRCX now passes >= 60 -> buys LRCX, reaches 2 holdings -> STOPS scanning!
    q_day2 = [
        _make_quant("JNJ", passed=True, score=80.0, ewma_vol=0.20),
        _make_quant("LRCX", passed=True, score=74.0, ewma_vol=0.30),
        _make_quant("MU", passed=False, score=50.0, ewma_vol=0.30),
    ]
    plan2 = build_paper_rebalance_plan(
        run_date=date(2026, 1, 8),
        state=state1,
        active_watchlist=["JNJ", "LRCX", "MU"],
        quant_results=q_day2,
        latest_prices_usd=prices,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        watchlist_review_action_override="ALREADY_REVIEWED_THIS_MONTH",
    )
    assert plan2.fresh_deposit_usd == 0.0  # Already deposited for Jan
    buy_orders2 = [o for o in plan2.orders if o.action == "BUY_NEW"]
    assert len(buy_orders2) == 1
    assert buy_orders2[0].ticker == "LRCX"
    assert plan2.scan_stopped_after is True

    state2 = _record_plan_execution_to_ledger_and_state(
        plan=plan2,
        state=state1,
        executed_fills={("BUY_NEW", "LRCX"): (buy_orders2[0].shares, 100.0, 1.0)},
        ledger_path=paper_ledger,
        state_path=state_file,
    )
    assert state2.period_scan_stopped is True

    # Day 3 (Jan 12): Even though MU passes now, period scan is stopped -> zero new buys
    q_day3 = [_make_quant("MU", passed=True, score=90.0, ewma_vol=0.20)]
    plan3 = build_paper_rebalance_plan(
        run_date=date(2026, 1, 12),
        state=state2,
        active_watchlist=["JNJ", "LRCX", "MU"],
        quant_results=q_day3,
        latest_prices_usd=prices,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        watchlist_review_action_override="ALREADY_REVIEWED_THIS_MONTH",
    )
    assert [o for o in plan3.orders if o.action == "BUY_NEW"] == []

    # Verify isolated paper_ledger.json recorded DEPOSIT + 2 BUYs cleanly
    evs = load_ledger(paper_ledger)
    assert len(evs) == 3
    assert [e.event_type for e in evs] == ["DEPOSIT", "BUY", "BUY"]
    assert PAPER_LEDGER_PATH != DEFAULT_LEDGER_PATH


def test_next_period_rollover_vs_exit_and_profit_compounding():
    # Held JNJ (bought at 200, now 220, still passes -> ROLLOVER)
    # Held LRCX (bought at 100, now 140 = +40% profit, failed gate -> SELL_EXIT & compound profit!)
    prev_state = PaperRebalanceState(
        last_watchlist_review_month="2026-01",
        current_period_month="2026-01",
        period_payday_deposited=True,
        period_scan_stopped=True,
        settled_cash_usd=500.0,
        positions={
            "JNJ": PaperPositionState("JNJ", "2026-01-05", 2.0, 200.0, "2026-01"),
            "LRCX": PaperPositionState("LRCX", "2026-01-05", 5.0, 100.0, "2026-01"),
        },
    )
    q_feb = [
        _make_quant("JNJ", passed=True, score=84.0, ewma_vol=0.20),
        _make_quant("LRCX", passed=False, score=52.0, ewma_vol=0.30),
        _make_quant("MU", passed=True, score=78.0, ewma_vol=0.25),
    ]
    prices_feb = {"JNJ": 220.0, "LRCX": 140.0, "MU": 150.0}

    plan_feb = build_paper_rebalance_plan(
        run_date=date(2026, 2, 5),
        state=prev_state,
        active_watchlist=["JNJ", "LRCX", "MU"],
        quant_results=q_feb,
        latest_prices_usd=prices_feb,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        monthly_budget_twd=50000.0,  # 1562.50 USD
        compound_profits=True,
        watchlist_review_action_override="KEEP_STILL_GREEN",
    )

    actions = {o.ticker: o.action for o in plan_feb.orders}
    assert actions["JNJ"] == "HOLD_ROLLOVER"
    assert actions["LRCX"] == "SELL_EXIT"
    assert actions["MU"] == "BUY_NEW"

    # Total equity should include:
    # JNJ MV (2*220=440) + prior cash (500) + LRCX compounded proceeds (5*140=700) + fresh deposit (1562.50) = 3202.50
    assert abs(plan_feb.total_equity_usd - 3202.50) < 0.1

    # AI Shadow Mode must append verdict tags onto BUY_NEW & HOLD_ROLLOVER WITHOUT blocking or changing actions
    attach_ai_shadow_notes_to_plan(
        plan_feb,
        {
            "MU": "[AI影子: BROKEN (22分) ⚠️紅燈警示(僅記錄不擋單)]",
            "JNJ": "[AI影子: STRONG (85分)]",
        },
    )
    orders_by_t = {o.ticker: o for o in plan_feb.orders}
    assert orders_by_t["MU"].action == "BUY_NEW"
    assert "[AI影子: BROKEN (22分)" in orders_by_t["MU"].reason
    assert orders_by_t["JNJ"].action == "HOLD_ROLLOVER"
    assert "[AI影子: STRONG (85分)]" in orders_by_t["JNJ"].reason
    assert "[AI影子:" not in orders_by_t["LRCX"].reason


def test_50_50_core_dca_and_active_split(tmp_path: Path):
    # Monthly NT$50,000 split 50/50 -> NT$25,000 Core Passive DCA (SPY) + NT$25,000 Active Submartingale
    state0 = PaperRebalanceState()
    q_jan = [
        _make_quant("JNJ", passed=True, score=82.0, ewma_vol=0.20),
        _make_quant("MU", passed=True, score=76.0, ewma_vol=0.25),
    ]
    prices = {"SPY": 600.0, "JNJ": 200.0, "MU": 150.0}
    plan1 = build_paper_rebalance_plan(
        run_date=date(2026, 1, 5),
        state=state0,
        active_watchlist=["JNJ", "MU"],
        quant_results=q_jan,
        latest_prices_usd=prices,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        monthly_budget_twd=50000.0,
        dca_split_ratio=0.5,
        dca_ticker="SPY",
        watchlist_review_action_override="KEEP_STILL_GREEN",
    )
    assert plan1.dca_fresh_deposit_twd == 25000.0
    assert plan1.fresh_deposit_twd == 25000.0
    assert abs(plan1.dca_fresh_deposit_usd - 781.25) < 0.05
    assert abs(plan1.fresh_deposit_usd - 781.25) < 0.05

    dca_orders = [o for o in plan1.orders if o.action == "BUY_DCA"]
    active_orders = [o for o in plan1.orders if o.action == "BUY_NEW"]
    assert len(dca_orders) == 1
    assert dca_orders[0].ticker == "SPY"
    assert dca_orders[0].strategy_tag == "核心被動 DCA"
    assert abs(dca_orders[0].est_notional_usd - 781.25) < 0.05
    assert len(active_orders) == 2

    paper_ledger = tmp_path / "paper_ledger_split.json"
    state_file = tmp_path / "paper_state_split.json"
    fills = {
        ("BUY_DCA", "SPY"): (dca_orders[0].shares, 600.0, 0.35),
        ("BUY_NEW", "JNJ"): (active_orders[0].shares, 200.0, 0.35),
        ("BUY_NEW", "MU"): (active_orders[1].shares, 150.0, 0.35),
    }
    state1 = _record_plan_execution_to_ledger_and_state(
        plan=plan1,
        state=state0,
        executed_fills=fills,
        ledger_path=paper_ledger,
        state_path=state_file,
    )
    assert state1.last_dca_executed_month == "2026-01"
    assert "SPY" not in state1.positions  # SPY is Core Passive DCA, never sold by active 21d exit logic
    assert set(state1.positions.keys()) == {"JNJ", "MU"}

    evs = load_ledger(paper_ledger)
    dca_evs = [e for e in evs if e.strategy_tag == "核心被動 DCA"]
    act_evs = [e for e in evs if e.strategy_tag == "主動下鞅策略"]
    assert [e.event_type for e in dca_evs] == ["DEPOSIT", "BUY"]
    assert [e.event_type for e in act_evs] == ["DEPOSIT", "BUY", "BUY"]

    # Same month later day: must NOT double-buy SPY
    plan_later = build_paper_rebalance_plan(
        run_date=date(2026, 1, 12),
        state=state1,
        active_watchlist=["JNJ", "MU"],
        quant_results=q_jan,
        latest_prices_usd=prices,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        monthly_budget_twd=50000.0,
        dca_split_ratio=0.5,
        dca_ticker="SPY",
        watchlist_review_action_override="ALREADY_REVIEWED_THIS_MONTH",
    )
    assert [o for o in plan_later.orders if o.action == "BUY_DCA"] == []


def test_sgov_idle_cash_sweep_and_unsweep(tmp_path: Path):
    # Period 1 (Jan 5): 2 stocks pass (25% cap each = 50% deployed) -> remaining 50% sweeps into SGOV!
    state0 = PaperRebalanceState()
    q_jan = [
        _make_quant("JNJ", passed=True, score=82.0, ewma_vol=0.20),
        _make_quant("MU", passed=True, score=76.0, ewma_vol=0.25),
    ]
    prices = {"SPY": 600.0, "SGOV": 100.0, "JNJ": 200.0, "MU": 150.0, "NVDA": 120.0, "PLTR": 80.0}
    plan1 = build_paper_rebalance_plan(
        run_date=date(2026, 1, 5),
        state=state0,
        active_watchlist=["JNJ", "MU", "NVDA", "PLTR"],
        quant_results=q_jan,
        latest_prices_usd=prices,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        monthly_budget_twd=50000.0,
        dca_split_ratio=0.5,
        dca_ticker="SPY",
        cash_sweep_ticker="SGOV",
        watchlist_review_action_override="KEEP_STILL_GREEN",
    )
    sweep_buys = [o for o in plan1.orders if o.action == "BUY_SWEEP"]
    assert len(sweep_buys) == 1
    assert sweep_buys[0].ticker == "SGOV"
    assert sweep_buys[0].strategy_tag == "主動下鞅策略"
    assert sweep_buys[0].est_notional_usd > 350.0  # ~50% of $781.25 active cash

    paper_ledger = tmp_path / "paper_ledger_sweep.json"
    state_file = tmp_path / "paper_state_sweep.json"
    fills1 = {
        (o.action, o.ticker): (o.shares, o.est_price_usd, 0.0)
        for o in plan1.orders
        if o.action in ("BUY_DCA", "BUY_NEW", "BUY_SWEEP")
    }
    state1 = _record_plan_execution_to_ledger_and_state(
        plan=plan1,
        state=state0,
        executed_fills=fills1,
        ledger_path=paper_ledger,
        state_path=state_file,
    )
    assert state1.sweep_ticker == "SGOV"
    assert state1.sweep_shares > 3.5

    # Period 2 (Feb 5): JNJ & MU hold rollover, NVDA & PLTR newly pass -> needs cash -> sells SGOV (SELL_SWEEP)!
    q_feb = [
        _make_quant("JNJ", passed=True, score=85.0, ewma_vol=0.20),
        _make_quant("MU", passed=True, score=80.0, ewma_vol=0.25),
        _make_quant("NVDA", passed=True, score=88.0, ewma_vol=0.20),
        _make_quant("PLTR", passed=True, score=86.0, ewma_vol=0.20),
    ]
    # Pretend fresh deposit is 0 by setting monthly_budget_twd=0 to force selling SGOV for NVDA & PLTR!
    plan2 = build_paper_rebalance_plan(
        run_date=date(2026, 2, 5),
        state=state1,
        active_watchlist=["JNJ", "MU", "NVDA", "PLTR"],
        quant_results=q_feb,
        latest_prices_usd=prices,
        regime_state=_bull_regime(),
        fx_rate_usd_to_twd=32.0,
        monthly_budget_twd=0.0,
        dca_split_ratio=0.5,
        dca_ticker="SPY",
        cash_sweep_ticker="SGOV",
        watchlist_review_action_override="KEEP_STILL_GREEN",
    )
    sell_sweeps = [o for o in plan2.orders if o.action == "SELL_SWEEP"]
    new_buys2 = [o for o in plan2.orders if o.action == "BUY_NEW"]
    assert len(sell_sweeps) == 1
    assert sell_sweeps[0].ticker == "SGOV"
    assert len(new_buys2) == 2
