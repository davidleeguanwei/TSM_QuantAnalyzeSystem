"""Offline unit tests for Taiwan Stock Automated Paper Trading Rebalancer (Yuanta fee model)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from engines.regime_filter import MarketRegimeState
from models.schemas import QuantCheckResult
from scripts.tw_paper_rebalance import (
    TAG_ACTIVE_SUBMARTINGALE,
    TAG_CORE_DCA,
    TwPaperState,
    build_tw_paper_rebalance_plan,
    calc_yuanta_tw_friction,
    record_tw_plan_to_ledger,
)
from services.portfolio_store import load_ledger


def _make_regime(regime: str = "BULL", mult: float = 1.0) -> MarketRegimeState:
    return MarketRegimeState(
        as_of_date="2027-01-05",
        market="TW",
        benchmark_ticker="0050.TW",
        regime=regime,  # type: ignore[arg-type]
        risk_multiplier=mult,
        close_vs_ma200_pct=0.10 if mult > 0 else -0.08,
        excess_mom_12m=0.15 if mult > 0 else -0.10,
        vol_20d_ann=0.16,
        explanation="test regime",
    )


def _make_quant(ticker: str, passed: bool = True, score: float = 75.0, vol: float = 0.25) -> QuantCheckResult:
    return QuantCheckResult(
        ticker=ticker,
        name=ticker,
        market="TW",
        asset_mode="STOCK",
        sample_days=252,
        t_statistic=2.5 if passed else -0.3,
        p_value=0.01 if passed else 0.60,
        is_statistically_submartingale=passed,
        quant_score=score,
        annualized_log_return=0.35 if passed else -0.05,
        annualized_excess_return=0.33 if passed else -0.07,
        annualized_volatility=vol,
        ewma_volatility=vol,
        sharpe_ratio=1.4 if passed else -0.2,
        max_drawdown=-0.12,
        hac_t_stat=2.5 if passed else -0.3,
        hac_p_value=0.01 if passed else 0.60,
        tsm_z_score=1.2 if passed else -0.5,
        target_vol_weight=min(0.25, 0.13 / vol) if passed else 0.0,
        rejection_reasons=[] if passed else ["test fail"],
    )


def test_yuanta_friction_rules() -> None:
    # 1. Yuanta DCA promo: flat NT$1 fee, 0 tax, +0.05% slippage
    px, comm, tax, fee = calc_yuanta_tw_friction("0050.TW", "BUY", 100, 200.0, commission_discount=0.60, is_dca_promo=True)
    assert px == 200.1
    assert comm == 1.0 and tax == 0.0 and fee == 1.0

    # 2. Odd-lot stock sell (<1000 shares): min NT$1 commission + 0.30% tax
    px_s, comm_s, tax_s, fee_s = calc_yuanta_tw_friction("2330.TW", "SELL", 10, 1000.0, commission_discount=0.60)
    assert px_s == 999.0
    assert comm_s == 8.0  # floor(9990 * 0.001425 * 0.6) = 8
    assert tax_s == 29.0  # floor(9990 * 0.003) = 29
    assert fee_s == 37.0

    # 3. Bond ETF 00864B.TWO sell: 0% securities tax!
    _, comm_b, tax_b, _ = calc_yuanta_tw_friction("00864B.TWO", "SELL", 200, 45.0, commission_discount=0.60)
    assert tax_b == 0.0
    assert comm_b >= 1.0


def test_tw_paper_50_50_plan_and_ledger_isolation(tmp_path: Path) -> None:
    state = TwPaperState()
    q_list = [
        _make_quant("2412.TW", passed=True, score=83.0, vol=0.16),
        _make_quant("2395.TW", passed=True, score=74.0, vol=0.35),
        _make_quant("2330.TW", passed=False, score=45.0, vol=0.30),
    ]
    prices = {
        "0050.TW": 200.0,
        "00864B.TWO": 45.0,
        "2412.TW": 130.0,
        "2395.TW": 400.0,
        "2330.TW": 1000.0,
    }
    plan = build_tw_paper_rebalance_plan(
        run_date=date(2027, 1, 5),
        state=state,
        active_watchlist=["2412.TW", "2395.TW", "2330.TW"],
        quant_results=q_list,
        latest_prices_twd=prices,
        regime_state=_make_regime("BULL", 1.0),
        monthly_budget_twd=50000.0,
        dca_split_ratio=0.50,
        commission_discount=0.60,
    )

    assert plan.dca_fresh_deposit_twd == 25000.0
    assert plan.active_fresh_deposit_twd == 25000.0

    actions = {o.action for o in plan.orders}
    assert "BUY_DCA" in actions
    assert "BUY_NEW" in actions
    assert "BUY_SWEEP" in actions  # 2 active stocks bought -> remaining cash sweeps into 00864B.TWO

    dca_orders = [o for o in plan.orders if o.action == "BUY_DCA"]
    assert len(dca_orders) == 1
    assert dca_orders[0].ticker == "0050.TW"
    assert dca_orders[0].total_fee_twd == 1.0
    assert dca_orders[0].strategy_tag == TAG_CORE_DCA

    active_buys = [o for o in plan.orders if o.action == "BUY_NEW"]
    assert {o.ticker for o in active_buys} == {"2412.TW", "2395.TW"}
    assert all(o.strategy_tag == TAG_ACTIVE_SUBMARTINGALE for o in active_buys)

    ledger_p = tmp_path / "tw_paper_ledger.json"
    state_p = tmp_path / "tw_paper_state.json"
    updated = record_tw_plan_to_ledger(plan, ledger_path=ledger_p, state_path=state_p)
    events = load_ledger(ledger_p)
    assert len(events) >= 5  # 2 deposits + 1 DCA buy + 2 active buys + 1 sweep buy
    assert updated.sweep_shares > 0
    assert len(updated.positions) == 2


def test_weekend_guard_skips_execution() -> None:
    from scripts.tw_paper_rebalance import main as tw_main

    # 2027-01-02 is Saturday -> must return 0 immediately without touching network or ledger
    rc = tw_main(["--as-of", "2027-01-02"])
    assert rc == 0

