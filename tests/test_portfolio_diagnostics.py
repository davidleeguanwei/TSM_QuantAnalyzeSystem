"""Unit tests for zero-overfitting portfolio diagnostics (correlation/PCA/sector, bootstrap, plateau)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List

import numpy as np

from engines.portfolio_diagnostics import (
    compute_deflated_sharpe_ratio,
    compute_diversification_diagnostics,
    compute_idle_capital_allocation,
    estimate_dsr_from_summary,
    resolve_ticker_sector,
    run_block_bootstrap_stress_test,
    run_parameter_plateau_check,
)
from engines.strict_walk_forward_backtest import (
    FrictionConfig,
    WalkForwardConfig,
    run_strict_walk_forward_backtest,
)
from models.schemas import MarketType, PricePoint, StockRawBundle


def _make_bundle(
    ticker: str,
    daily_log_rets: np.ndarray,
    market: MarketType = "US",
    start: date = date(2021, 1, 4),
) -> StockRawBundle:
    prices: List[PricePoint] = []
    px = 100.0
    cur = start
    for r in daily_log_rets:
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        open_px = px
        px = px * float(np.exp(r))
        prices.append(
            PricePoint(
                date=cur.isoformat(),
                open=round(open_px, 4),
                high=round(max(open_px, px) * 1.005, 4),
                low=round(min(open_px, px) * 0.995, 4),
                close=round(px, 4),
                volume=10_000_000.0,
            )
        )
        cur += timedelta(days=1)
    return StockRawBundle(ticker=ticker, name=ticker, market=market, prices=prices)


def test_diversification_detects_concentrated_vs_diverse_pools() -> None:
    rng = np.random.default_rng(7)
    n = 300
    common = rng.normal(0.0006, 0.015, size=n)

    # Highly correlated semiconductor-only pool
    conc_bundles: Dict[str, StockRawBundle] = {
        "NVDA": _make_bundle("NVDA", common + rng.normal(0, 0.003, size=n)),
        "AMD": _make_bundle("AMD", common + rng.normal(0, 0.003, size=n)),
        "AVGO": _make_bundle("AVGO", common + rng.normal(0, 0.003, size=n)),
        "MU": _make_bundle("MU", common + rng.normal(0, 0.003, size=n)),
    }
    diag_conc = compute_diversification_diagnostics(conc_bundles, market="US", lookback_days=252)
    assert diag_conc.universe_size == 4
    assert diag_conc.avg_pairwise_corr > 0.85
    assert diag_conc.pc1_variance_ratio > 0.85
    assert diag_conc.effective_n_bets < 1.3
    assert diag_conc.top_sector == "半導體/AI"
    assert diag_conc.top_sector_share == 1.0
    assert diag_conc.health_level == "CONCENTRATED"

    # Independent cross-sector pool
    div_bundles: Dict[str, StockRawBundle] = {
        "NVDA": _make_bundle("NVDA", rng.normal(0.0005, 0.015, size=n)),
        "JPM": _make_bundle("JPM", rng.normal(0.0005, 0.015, size=n)),
        "LLY": _make_bundle("LLY", rng.normal(0.0005, 0.015, size=n)),
        "XOM": _make_bundle("XOM", rng.normal(0.0005, 0.015, size=n)),
        "WMT": _make_bundle("WMT", rng.normal(0.0005, 0.015, size=n)),
    }
    diag_div = compute_diversification_diagnostics(div_bundles, market="US", lookback_days=252)
    assert diag_div.avg_pairwise_corr < 0.20
    assert diag_div.pc1_variance_ratio < 0.40
    assert diag_div.effective_n_bets > 3.5
    assert diag_div.top_sector_share <= 0.25
    assert diag_div.health_level == "HEALTHY"


def test_sector_resolver_tw_and_us() -> None:
    assert resolve_ticker_sector("2330.TW", "TW") == "半導體"
    assert resolve_ticker_sector("0050.TW", "TW") == "大盤指數 ETF"
    assert resolve_ticker_sector("NVDA", "US") == "半導體/AI"
    assert resolve_ticker_sector("BNY", "US") == "金融"
    assert resolve_ticker_sector("GEV", "US") == "工業/能源設備"
    assert resolve_ticker_sector("MO", "US") == "必需消費"
    assert resolve_ticker_sector("UNKNOWN_XYZ", "US") == "其他/未分類"


def test_block_bootstrap_and_parameter_plateau_end_to_end() -> None:
    rng = np.random.default_rng(123)
    n = 650  # ~2.5 years
    bm_rets = rng.normal(0.0004, 0.009, size=n)
    bm = _make_bundle("SPY", bm_rets, market="US")
    bundles = {
        "NVDA": _make_bundle("NVDA", bm_rets * 1.1 + rng.normal(0.0008, 0.010, size=n)),
        "LLY": _make_bundle("LLY", bm_rets * 0.6 + rng.normal(0.0007, 0.009, size=n)),
        "JPM": _make_bundle("JPM", bm_rets * 0.8 + rng.normal(0.0005, 0.009, size=n)),
    }
    cfg = WalkForwardConfig(
        market="US",
        asset_mode="STOCK",
        holding_days=21,
        rebalance_step_days=21,
        significance_level=0.05,
        max_single_weight=0.5,
        friction=FrictionConfig.for_market("US", "STOCK"),
    )
    rep = run_strict_walk_forward_backtest(bundles, bm, cfg)

    # 1. Block Bootstrap
    boot = run_block_bootstrap_stress_test(rep, block_size=21, n_simulations=300, seed=42)
    assert boot.n_simulations == 300
    assert len(boot.simulated_mdds) == 300
    assert boot.boot_mdd_p99 <= boot.boot_mdd_p95 <= boot.boot_mdd_p50 <= 0.0
    assert 0.0 <= boot.prob_positive_cagr <= 1.0
    assert boot.stress_verdict != ""

    # 2. 3x3 Parameter Plateau
    plateau = run_parameter_plateau_check(bundles, bm, cfg)
    assert len(plateau.cells) == 9
    assert sum(1 for c in plateau.cells if c.is_base) == 1
    assert 0.0 <= plateau.positive_oos_ratio <= 1.0
    assert plateau.plateau_verdict != ""


def test_same_ticker_rollover_reduces_redundant_friction() -> None:
    rng = np.random.default_rng(99)
    n = 550
    bm = _make_bundle("0050.TW", rng.normal(0.0005, 0.008, size=n), market="TW")
    strong = _make_bundle("2330.TW", rng.normal(0.0014, 0.008, size=n), market="TW")
    cfg_no_roll = WalkForwardConfig(
        market="TW",
        asset_mode="STOCK",
        holding_days=21,
        rebalance_step_days=21,
        significance_level=0.05,
        max_single_weight=1.0,
        rollover_same_ticker=False,
        friction=FrictionConfig.for_market("TW", "STOCK"),
    )
    cfg_roll = cfg_no_roll.model_copy(update={"rollover_same_ticker": True})
    rep_no = run_strict_walk_forward_backtest({"2330.TW": strong}, bm, cfg_no_roll)
    rep_yes = run_strict_walk_forward_backtest({"2330.TW": strong}, bm, cfg_roll)

    assert rep_yes.full_metrics.total_friction_drag < rep_no.full_metrics.total_friction_drag
    assert rep_yes.full_metrics.net_cagr > rep_no.full_metrics.net_cagr


def test_idle_capital_allocation_vol_target_and_full_invest() -> None:
    from types import SimpleNamespace

    mock_q = [
        SimpleNamespace(
            ticker="NVDA",
            is_statistically_submartingale=True,
            target_vol_weight=0.25,
            quant_score=85.0,
            ewma_volatility=0.38,
            annualized_volatility=0.40,
        ),
        SimpleNamespace(
            ticker="LLY",
            is_statistically_submartingale=True,
            target_vol_weight=0.15,
            quant_score=78.0,
            ewma_volatility=0.25,
            annualized_volatility=0.26,
        ),
        SimpleNamespace(
            ticker="FAIL",
            is_statistically_submartingale=False,
            target_vol_weight=0.0,
            quant_score=30.0,
            ewma_volatility=0.50,
            annualized_volatility=0.50,
        ),
    ]
    prices = {"NVDA": 100.0, "LLY": 500.0}

    # Mode 1: vol_target preserves 60% idle cash
    p_vol = compute_idle_capital_allocation(mock_q, total_capital=1000.0, market="US", mode="vol_target", price_map=prices)
    assert len(p_vol.rows) == 2
    assert p_vol.total_allocated_amount == 400.0
    assert p_vol.remaining_cash == 600.0
    assert p_vol.rows[0].ticker == "NVDA"
    assert p_vol.rows[0].allocated_amount == 250.0
    assert p_vol.rows[0].estimated_shares == 2.5

    # Mode 2: full_invest scales 0.25 / 0.15 proportionally to 100%
    p_full = compute_idle_capital_allocation(mock_q, total_capital=1000.0, market="US", mode="full_invest", price_map=prices)
    assert abs(p_full.total_allocated_amount - 1000.0) <= 0.05
    assert p_full.remaining_cash <= 0.05
    assert p_full.rows[0].allocated_amount == 625.0
    assert p_full.rows[1].allocated_amount == 375.0

    # Mode 3: SIDEWAYS regime (risk_multiplier=0.5) caps single 0.916 weight at 50%
    tw_q = [
        SimpleNamespace(
            ticker="2412.TW",
            is_statistically_submartingale=True,
            target_vol_weight=0.916,
            quant_score=79.7,
            ewma_volatility=0.164,
            annualized_volatility=0.164,
        )
    ]
    p_sideways = compute_idle_capital_allocation(
        tw_q, total_capital=100_000.0, market="TW", mode="vol_target", price_map={"2412.TW": 170.0}, risk_multiplier=0.5
    )
    assert p_sideways.total_allocated_amount == 50_000.0
    assert p_sideways.remaining_cash == 50_000.0
    assert p_sideways.rows[0].applied_weight == 0.5



def test_deflated_sharpe_ratio_penalizes_trials_and_fat_tails() -> None:
    # Higher n_trials must raise hurdle_sharpe_ann and lower DSR probability
    r_small_n = estimate_dsr_from_summary(annualized_sharpe=1.8, trading_days=1260, n_trials=10)
    r_large_n = estimate_dsr_from_summary(annualized_sharpe=1.8, trading_days=1260, n_trials=40000)
    assert r_large_n.hurdle_sharpe_ann > r_small_n.hurdle_sharpe_ann
    assert r_large_n.dsr_probability < r_small_n.dsr_probability

    # Strong Sharpe (2.8 over 5Y even after 40,000 trials) should pass >= 95%
    r_strong = estimate_dsr_from_summary(annualized_sharpe=2.8, trading_days=1260, n_trials=40000)
    assert r_strong.dsr_probability >= 0.95
    assert r_strong.badge.startswith("🟢")

    # Negative skew & fat tails should penalize DSR vs normal distribution
    r_norm = estimate_dsr_from_summary(annualized_sharpe=2.3, trading_days=1260, n_trials=10000, skewness=0.0, kurtosis=3.0)
    r_fat = estimate_dsr_from_summary(annualized_sharpe=2.3, trading_days=1260, n_trials=10000, skewness=-1.2, kurtosis=12.0)
    assert r_fat.dsr_probability < r_norm.dsr_probability

    # Direct series helper
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0012, 0.008, size=1260)
    r_series = compute_deflated_sharpe_ratio(rets, n_trials=500, rf_annual=0.04)
    assert 0.0 <= r_series.dsr_probability <= 1.0
    assert r_series.trading_days == 1260



