"""Unit tests for refactored Layer 2 dual-track Submartingale / TSMOM engine (engines/quant_filter.py)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from engines.quant_filter import (
    QuantConfig,
    apply_bh_fdr,
    compute_ewma_volatility,
    compute_newey_west_hac_ttest,
    evaluate_batch,
    evaluate_submartingale,
)
from models.exceptions import InvalidPriceDataError
from models.schemas import MarketType, PricePoint, StockRawBundle


def _build_bundle_from_closes(
    closes: np.ndarray,
    ticker: str = "SYNTH",
    market: MarketType = "US",
    reverse_order: bool = False,
    volume: int = 200_000,
) -> StockRawBundle:
    """Construct a valid StockRawBundle from a 1D array of close prices."""
    start = date(2025, 1, 2)
    points = []
    for i, c in enumerate(closes):
        day = start + timedelta(days=i)
        c_val = float(c)
        points.append(
            PricePoint(
                date=day.isoformat(),
                open=c_val,
                high=c_val * 1.005,
                low=c_val * 0.995,
                close=c_val,
                volume=volume,
            )
        )
    if reverse_order:
        points = list(reversed(points))

    return StockRawBundle(
        ticker=ticker,
        name=f"Synthetic {ticker}",
        market=market,
        prices=points,
    )


def _simulate_gbm_closes(
    n_days: int,
    mu_ann: float,
    sigma_ann: float,
    seed: int,
    s0: float = 100.0,
) -> np.ndarray:
    """Simulate geometric Brownian motion with exact daily log-return drift/vol."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    daily_returns = rng.normal(loc=mu_ann * dt, scale=sigma_ann * np.sqrt(dt), size=n_days - 1)
    log_prices = np.concatenate([[np.log(s0)], np.log(s0) + np.cumsum(daily_returns)])
    return np.exp(log_prices)


def test_strong_submartingale_passes_stock_and_etf():
    """1. Strong Submartingale (mu=0.35, sigma=0.14) passes in both STOCK and ETF modes."""
    closes = _simulate_gbm_closes(n_days=252, mu_ann=0.35, sigma_ann=0.14, seed=4)
    bundle = _build_bundle_from_closes(closes, ticker="STRONG", market="US")

    res_stock = evaluate_submartingale(bundle, config=QuantConfig(asset_mode="STOCK"))
    res_etf = evaluate_submartingale(bundle, config=QuantConfig(asset_mode="ETF"))

    assert res_stock.is_statistically_submartingale is True
    assert res_stock.hac_p_value is not None and res_stock.hac_p_value < 0.05
    assert res_stock.tsm_z_score is not None and res_stock.tsm_z_score > 0.0
    assert res_stock.ewma_volatility is not None and res_stock.ewma_volatility > 0.0
    assert res_stock.quant_score > 65.0
    assert res_stock.rejection_reasons == []
    assert "✅ 通過嚴格量化檢定" in res_stock.judgment_summary

    assert res_etf.is_statistically_submartingale is True
    assert res_etf.asset_mode == "ETF"


def test_pure_random_walk_martingale_fails():
    """2. Pure Martingale random walk (mu=0.0, sigma=0.20) fails HAC Submartingale check."""
    closes = _simulate_gbm_closes(n_days=252, mu_ann=0.0, sigma_ann=0.20, seed=123)
    bundle = _build_bundle_from_closes(closes, ticker="MARTINGALE", market="US")

    result = evaluate_submartingale(bundle)
    assert result.is_statistically_submartingale is False
    assert any("HAC 統計顯著性不足" in r for r in result.rejection_reasons)
    assert "❌ 未通過量化檢定" in result.judgment_summary


def test_regime_shift_midterm_momentum_divergence_blocked():
    """3. First 140d uptrend + last 110d downtrend -> blocked by 6-1M midterm momentum divergence."""
    rng = np.random.default_rng(7)
    r_up = 0.005 + rng.normal(0.0, 0.003, size=140)
    r_down = -0.0012 + rng.normal(0.0, 0.003, size=110)
    all_r = np.concatenate([r_up, r_down])
    closes = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(all_r)]))

    bundle = _build_bundle_from_closes(closes, ticker="TOP_DIVERGE", market="TW")
    result = evaluate_submartingale(bundle, config=QuantConfig(asset_mode="STOCK"))

    assert result.is_statistically_submartingale is False
    assert any("中期動能背離" in r for r in result.rejection_reasons)


def test_asymmetric_downside_vol_spike_blocks_crash_not_upside_gap():
    """4. Asymmetric downside vol blocks crash acceleration, but does NOT penalize an upside earnings gap."""
    rng = np.random.default_rng(99)
    r_calm = 0.002 + rng.normal(0.0, 0.003, size=230)

    # Case A: recent 20 days have sharp downside selloffs -> blocked
    r_crash = np.array([0.002, -0.025] * 10)
    closes_crash = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(np.concatenate([r_calm, r_crash]))]))
    res_crash = evaluate_submartingale(_build_bundle_from_closes(closes_crash, ticker="CRASH", market="US"))
    assert res_crash.is_statistically_submartingale is False
    assert any("非對稱下行波動突增" in r for r in res_crash.rejection_reasons)

    # Case B: recent 20 days have positive earnings gap-ups and calm low downside -> NOT blocked by downside spike
    r_gap_up = np.array([0.04, 0.002] * 10)
    closes_up = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(np.concatenate([r_calm, r_gap_up]))]))
    res_up = evaluate_submartingale(_build_bundle_from_closes(closes_up, ticker="EARNINGS_GAP", market="US"))
    assert res_up.downside_vol_spike_ratio is not None
    assert res_up.downside_vol_spike_ratio <= 1.6
    assert not any("非對稱下行波動突增" in r for r in res_up.rejection_reasons)


def test_liquidity_guard_blocks_illiquid_stock():
    """5. Liquidity guard rejects low-ADV tickers when enforce_liquidity_guard=True."""
    closes = _simulate_gbm_closes(n_days=252, mu_ann=0.35, sigma_ann=0.14, seed=4)
    illiquid_bundle = _build_bundle_from_closes(closes, ticker="TINY", market="US", volume=100)

    res = evaluate_submartingale(illiquid_bundle, config=QuantConfig(enforce_liquidity_guard=True))
    assert res.is_statistically_submartingale is False
    assert any("流動性不足" in r for r in res.rejection_reasons)


def test_zero_volatility_constant_price_edge_case():
    """6. Constant price 100.0 for 100 days returns quant_score=0.0 without NaN or exception."""
    closes = np.full(100, 100.0)
    bundle = _build_bundle_from_closes(closes, ticker="FLAT", market="TW")

    result = evaluate_submartingale(bundle)
    assert result.quant_score == 0.0
    assert result.t_statistic == 0.0
    assert result.p_value == 1.0
    assert result.sharpe_ratio == 0.0
    assert result.annualized_volatility == 0.0
    assert result.is_statistically_submartingale is False
    assert not np.isnan(result.quant_score)


def test_invalid_non_positive_price_raises():
    """7. Non-positive close price must raise InvalidPriceDataError before np.log."""
    closes = np.full(80, 50.0)
    closes[30] = 0.0
    bundle = _build_bundle_from_closes(closes, ticker="BAD_PRICE", market="US")

    with pytest.raises(InvalidPriceDataError):
        evaluate_submartingale(bundle)


def test_chronological_sort_and_batch_fdr_ranking():
    """8. Reverse-ordered input is invariant; evaluate_batch populates BH-FDR q-values and ranks descending."""
    closes_strong = _simulate_gbm_closes(n_days=252, mu_ann=0.35, sigma_ann=0.12, seed=10)
    closes_flat = np.full(100, 100.0)

    bundle_asc = _build_bundle_from_closes(closes_strong, ticker="ASC", reverse_order=False)
    bundle_desc = _build_bundle_from_closes(closes_strong, ticker="DESC", reverse_order=True)
    bundle_flat = _build_bundle_from_closes(closes_flat, ticker="FLAT")

    res_asc = evaluate_submartingale(bundle_asc)
    res_desc = evaluate_submartingale(bundle_desc)
    assert res_asc.annualized_log_return == pytest.approx(res_desc.annualized_log_return)
    assert res_asc.t_statistic == pytest.approx(res_desc.t_statistic)
    assert res_asc.quant_score == res_desc.quant_score

    ranked = evaluate_batch([bundle_flat, bundle_asc], config=QuantConfig())
    assert [r.ticker for r in ranked] == ["ASC", "FLAT"]
    assert ranked[0].quant_score >= ranked[1].quant_score
    assert all(r.fdr_q_value is not None for r in ranked)

    q_vals = apply_bh_fdr([0.001, 0.04, 0.50])
    assert q_vals[0] <= q_vals[1] <= q_vals[2]


def test_ewma_vol_and_hac_ttest_math():
    """9. Direct sanity check for MOP (2012) EWMA volatility and Newey-West HAC t-test."""
    rng = np.random.default_rng(1234)
    rets = rng.normal(loc=0.0015, scale=0.01, size=252)
    ewma_v = compute_ewma_volatility(rets, center_of_mass=60.0)
    assert 0.08 < ewma_v < 0.25

    t_hac, p_hac = compute_newey_west_hac_ttest(rets)
    assert t_hac > 1.5
    assert 0.0 <= p_hac < 0.10


def test_c2_v13_defaults_consistency():
    """10. Verify C2_v13 defaults and 21-day holding period are synchronized across engines."""
    from engines.backtester import BacktestConfig
    from engines.strict_walk_forward_backtest import WalkForwardConfig

    q_cfg = QuantConfig()
    assert q_cfg.use_dynamic_rf is True
    assert q_cfg.significance_level == pytest.approx(0.10)
    assert q_cfg.max_vol_normalized_drawdown == pytest.approx(1.25)
    assert q_cfg.target_annual_vol == pytest.approx(0.13)
    assert q_cfg.max_single_weight == pytest.approx(0.25)

    wf_cfg = WalkForwardConfig(market="TW")
    assert wf_cfg.holding_days == 21
    assert wf_cfg.rebalance_step_days == 21
    assert wf_cfg.significance_level == pytest.approx(0.10)
    assert wf_cfg.target_annual_vol == pytest.approx(0.13)
    assert wf_cfg.use_dynamic_rf is True
    assert wf_cfg.max_vol_normalized_drawdown == pytest.approx(1.25)

    bt_cfg = BacktestConfig(tickers=["2330.TW"], market="TW", evaluation_dates=["2026-01-02"])
    assert bt_cfg.holding_days == 21
    assert bt_cfg.significance_level == pytest.approx(0.10)


def test_pit_dynamic_rf_provider():
    """11. Verify strictly Point-in-Time risk-free rate lookups for TW (CBC) and US (^IRX)."""
    from services.rf_rate_provider import get_latest_rf_info, get_pit_risk_free_rate

    assert get_pit_risk_free_rate("2021-06-01", "TW", allow_network=False) == pytest.approx(0.01125)
    assert get_pit_risk_free_rate("2024-05-01", "TW", allow_network=False) == pytest.approx(0.02000)
    assert get_pit_risk_free_rate("2026-12-31", "TW", allow_network=False) == pytest.approx(0.02125)

    us_2021 = get_pit_risk_free_rate("2021-06-01", "US", allow_network=False)
    us_2024 = get_pit_risk_free_rate("2024-06-03", "US", allow_network=False)
    assert 0.0 <= us_2021 < 0.01  # Near-zero rate era in 2021
    assert us_2024 > 0.04         # High-rate era in 2024

    tw_rate, _, tw_dt = get_latest_rf_info("TW", allow_network=False)
    assert tw_rate == pytest.approx(0.02125)
    assert tw_dt == "2026-12-18"


def test_vol_normalized_drawdown_gate():
    """12. Verify Gate 5 uses |MDD| / eff_vol <= 1.25 instead of hardcoded -35%."""
    # Low-vol stock with -28% drawdown (|MDD|/vol > 1.25) should be rejected by Gate 5
    closes_low_vol = np.concatenate([
        np.linspace(100.0, 125.0, 120),
        np.linspace(125.0, 90.0, 20),   # -28% drawdown
        np.linspace(90.0, 140.0, 120),
    ])
    res_low = evaluate_submartingale(_build_bundle_from_closes(closes_low_vol, ticker="LOWVOL"), config=QuantConfig(use_dynamic_rf=False))
    assert any("波動度標準化回撤" in r for r in res_low.rejection_reasons)

