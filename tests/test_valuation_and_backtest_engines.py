"""Unit & real-ticker verification tests for SPEC 07 valuation and PIT backtest engines."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import List

import numpy as np
import pytest

from engines.valuation_backtest_engine import run_fair_value_5y_backtest
from engines.valuation_engine import (
    DailyBar,
    QuarterlyFinancialRecord,
    StockRankingRow,
    TickerFundamentalsBundle,
    classify_growth_profile,
    compute_dynamic_fair_value,
    evaluate_ticker_ranking_row,
    fetch_ticker_fundamentals_bundle,
    sort_ranking_rows,
)


def _make_synthetic_bars(
    n_days: int = 1500,
    start_price: float = 100.0,
    daily_drift: float = 0.0005,
    daily_vol: float = 0.01,
    dividend_every: int = 0,
    dividend_amt: float = 0.0,
    seed: int = 42,
) -> List[DailyBar]:
    rng = np.random.default_rng(seed)
    d = date(2020, 1, 2)
    price = start_price
    bars: List[DailyBar] = []
    for i in range(n_days):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        ret = daily_drift + rng.normal(0.0, daily_vol)
        price = max(1.0, price * math.exp(ret))
        high = price * 1.01
        low = price * 0.99
        div = dividend_amt if (dividend_every > 0 and i > 0 and i % dividend_every == 0) else 0.0
        bars.append(
            DailyBar(
                date=d.isoformat(),
                open=price,
                high=high,
                low=low,
                close=price,
                volume=1_000_000,
                dividend=div,
            )
        )
        d += timedelta(days=1)
    return bars


def test_sort_ranking_rows_places_null_and_nan_at_bottom() -> None:
    rows = [
        StockRankingRow(symbol="A", name="A", market="US", sector="Tech", cagr_all=None),
        StockRankingRow(symbol="B", name="B", market="US", sector="Tech", cagr_all=0.20),
        StockRankingRow(symbol="C", name="C", market="US", sector="Tech", cagr_all=float("nan")),
        StockRankingRow(symbol="D", name="D", market="US", sector="Tech", cagr_all=-0.05),
        StockRankingRow(symbol="E", name="E", market="US", sector="Tech", cagr_all=0.10),
    ]

    asc = sort_ranking_rows(rows, "cagr_all", "asc")
    assert [r.symbol for r in asc[:3]] == ["D", "E", "B"]
    assert set(r.symbol for r in asc[3:]) == {"A", "C"}

    desc = sort_ranking_rows(rows, "cagr_all", "desc")
    assert [r.symbol for r in desc[:3]] == ["B", "E", "D"]
    assert set(r.symbol for r in desc[3:]) == {"A", "C"}

    default = sort_ranking_rows(rows, "cagr_all", "default")
    assert [r.symbol for r in default] == ["A", "B", "C", "D", "E"]


def test_strict_pit_filing_date_zero_lookahead() -> None:
    """Future financial record with filing_date > as_of_date MUST NOT influence fair value at t."""
    bars = _make_synthetic_bars(n_days=400, start_price=100.0, daily_drift=0.0002, daily_vol=0.005)
    t_mid = bars[250].date
    t_future = bars[300].date

    rec_past = [
        QuarterlyFinancialRecord(
            period_end="2020-03-31", filing_date="2020-05-01", eps=1.0, revenue=1000.0, shares=100.0, sps=10.0, bvps=20.0
        ),
        QuarterlyFinancialRecord(
            period_end="2020-06-30", filing_date="2020-08-01", eps=1.0, revenue=1000.0, shares=100.0, sps=10.0, bvps=20.0
        ),
        QuarterlyFinancialRecord(
            period_end="2020-09-30", filing_date="2020-11-01", eps=1.0, revenue=1000.0, shares=100.0, sps=10.0, bvps=20.0
        ),
        QuarterlyFinancialRecord(
            period_end="2020-12-31", filing_date="2021-01-15", eps=1.0, revenue=1000.0, shares=100.0, sps=10.0, bvps=20.0
        ),
    ]
    rec_with_future = rec_past + [
        QuarterlyFinancialRecord(
            period_end=t_mid,
            filing_date=t_future,  # Filed AFTER t_mid!
            eps=999.0,
            revenue=999_999.0,
            shares=100.0,
            sps=9999.99,
            bvps=9999.0,
        )
    ]

    v_clean = compute_dynamic_fair_value(
        profile="穩定複利型",
        asset_type="EQUITY",
        bars_up_to_t=bars[:251],
        records=rec_past,
        as_of_date=t_mid,
        allow_forward_estimates=False,
    )
    v_with_future = compute_dynamic_fair_value(
        profile="穩定複利型",
        asset_type="EQUITY",
        bars_up_to_t=bars[:251],
        records=rec_with_future,
        as_of_date=t_mid,
        allow_forward_estimates=False,
    )
    assert v_clean.fair_value == v_with_future.fair_value


def test_negative_eps_triggers_fallback_and_cyclical_never_uses_pe() -> None:
    bars = _make_synthetic_bars(n_days=400, start_price=50.0, daily_drift=0.0001, daily_vol=0.01)
    as_of = bars[-1].date
    loss_records = [
        QuarterlyFinancialRecord(
            period_end=f"2020-0{q*3 if q*3 < 10 else ''}{q*3 if q*3 >= 10 else ''}-28".replace("012", "12"),
            filing_date=f"2020-0{q*3 if q*3 < 10 else ''}{q*3 if q*3 >= 10 else ''}-28".replace("012", "12"),
            eps=-2.5,
            revenue=500.0,
            shares=50.0,
            sps=10.0,
            bvps=25.0,
        )
        for q in (1, 2, 3, 4)
    ]

    # High-growth stock with negative EPS must fallback cleanly (no NaN, positive fair value)
    v_growth = compute_dynamic_fair_value(
        profile="高爆發成長型",
        asset_type="EQUITY",
        bars_up_to_t=bars,
        records=loss_records,
        as_of_date=as_of,
        allow_forward_estimates=False,
    )
    assert v_growth.fair_value is not None and v_growth.fair_value > 0
    assert v_growth.is_fallback is True
    assert "PSR" in v_growth.model_name or "股價營收比" in v_growth.model_name or "趨勢線" in v_growth.model_name

    # Cyclical stock must strictly use PBR (NEVER PE)
    v_cyc = compute_dynamic_fair_value(
        profile="景氣循環型",
        asset_type="EQUITY",
        bars_up_to_t=bars,
        records=loss_records,
        as_of_date=as_of,
        allow_forward_estimates=False,
    )
    assert v_cyc.fair_value is not None and v_cyc.fair_value > 0
    assert "PBR" in v_cyc.model_name
    assert "PE" in v_cyc.model_name and "禁用 PE" in v_cyc.model_name


def test_backtest_excludes_pending_last_252_days_from_denominator() -> None:
    bars = _make_synthetic_bars(n_days=1400, start_price=100.0, daily_drift=0.0004, daily_vol=0.008)
    bundle = TickerFundamentalsBundle(
        symbol="TEST_ETF",
        name="Test ETF",
        market="US",
        sector="ETF",
        asset_type="ETF",
        bars=bars,
        quarterly_records=[],
    )
    report = run_fair_value_5y_backtest(bundle, profile="穩定複利型", step_days=5)
    assert report.total_samples > 200
    assert report.pending_samples > 40  # ~50 weekly samples in last 252 trading days
    assert report.evaluated_samples + report.pending_samples == report.total_samples
    assert report.hit_samples + report.miss_samples == report.evaluated_samples
    assert report.hit_rate is not None and 0.0 <= report.hit_rate <= 1.0


@pytest.mark.parametrize(
    "symbol,market,expected_asset_hint",
    [
        ("SPY", "US", "ETF"),        # 穩健複利型 ETF
        ("NVDA", "US", "EQUITY"),    # 高爆發成長股
        ("MU", "US", "EQUITY"),      # 景氣循環股 (美股記憶體)
        ("2603.TW", "TW", "EQUITY"), # 景氣循環股 (台股航運)
    ],
)
def test_real_market_tickers_end_to_end(symbol: str, market: str, expected_asset_hint: str) -> None:
    """Real-data end-to-end test across distinct real US/TW asset profiles (zero mock data)."""
    bundle = fetch_ticker_fundamentals_bundle(symbol, market, use_cache=True)  # type: ignore[arg-type]
    if bundle is None:
        pytest.skip(f"Network/cache unavailable for real ticker {symbol} in current environment")

    row = evaluate_ticker_ranking_row(bundle)
    assert row.symbol == symbol
    assert row.inception_date is not None
    assert row.cagr_all is not None and math.isfinite(row.cagr_all)
    assert row.mdd_all is not None and row.mdd_all < 0
    assert row.volatility_1y is not None and row.volatility_1y > 0
    assert row.t_obs_all is not None and math.isfinite(row.t_obs_all)
    assert row.trend_r2_all is not None and -1.0 <= row.trend_r2_all <= 1.0
    assert row.fair_value is not None and row.fair_value > 0
    assert row.undervalued_price == round(row.fair_value * (1.0 - row.margin_band_pct), 2)
    assert row.overvalued_price == round(row.fair_value * (1.0 + row.margin_band_pct), 2)
    assert row.valuation_basis_note != ""

    if symbol in ("MU", "2603.TW"):
        assert row.growth_profile == "景氣循環型"
        assert "PBR" in row.valuation_model_name or "禁用 PE" in row.valuation_model_name

    bt = run_fair_value_5y_backtest(bundle, profile=row.growth_profile, step_days=5)
    assert bt.total_samples >= 200
    assert bt.evaluated_samples >= 150
    assert bt.hit_rate is not None and 0.0 <= bt.hit_rate <= 1.0
    print(
        f"\n[{symbol}] profile={row.growth_profile_display} | CAGR={row.cagr_all*100:+.2f}% | "
        f"MDD={row.mdd_all*100:.2f}% | t_all={row.t_obs_all:.2f} | R2_all={row.trend_r2_all:.2f} | "
        f"Px={row.current_price} vs FV={row.fair_value} ({row.valuation_model_name}) | "
        f"5Y HitRate={bt.hit_rate*100:.1f}% ({bt.hit_samples}/{bt.evaluated_samples})"
    )
