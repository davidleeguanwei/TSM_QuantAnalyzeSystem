"""Unit tests for zero-lookahead Point-in-Time Fundamentals, 4-pillar anti-chasing, and masking."""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from engines.ai_evaluator import evaluate_and_build_report
from engines.backtester import anonymize_text, fetch_historical_blind_news
from models.schemas import (
    PointInTimeFundamentals,
    PricePoint,
    QuantCheckResult,
    StockRawBundle,
)
from services.fundamental_fetcher import fetch_point_in_time_fundamentals
from services.web_searcher import classify_source_tier


def _make_prices_df(start_date: str, n_days: int, start_price: float = 100.0, daily_step: float = 0.25) -> pd.DataFrame:
    dates = pd.bdate_range(start=start_date, periods=n_days)
    closes = [start_price + i * daily_step for i in range(n_days)]
    return pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates], "close": closes})


def test_zero_lookahead_point_in_time_fundamentals_at_2024_06_30():
    """1. Zero lookahead: at T0=2024-06-30, any quarter filed after 2024-07-01 must NEVER be read."""
    # Quarters: 2024-06-30 (+45d = 2024-08-14 > T0 -> MUST BE EXCLUDED!)
    #           2024-03-31 (+45d = 2024-05-15 <= T0 -> ALLOWED)
    #           2023-12-31 .. 2022-12-31 -> ALLOWED
    q_dates = [
        pd.Timestamp("2024-06-30"),  # FUTURE (must be ignored!)
        pd.Timestamp("2024-03-31"),
        pd.Timestamp("2023-12-31"),
        pd.Timestamp("2023-09-30"),
        pd.Timestamp("2023-06-30"),
        pd.Timestamp("2023-03-31"),
        pd.Timestamp("2022-12-31"),
    ]
    # Poison the 2024-06-30 column with absurd numbers (999999) so any leak is immediately caught
    q_income = pd.DataFrame(
        {
            q_dates[0]: [999_999.0, 999.0],
            q_dates[1]: [130.0, 3.0],  # YoY vs 2023-03-31 (100.0) = +30.0%
            q_dates[2]: [120.0, 2.5],  # YoY vs 2022-12-31 (100.0) = +20.0% -> accel = +10.0%
            q_dates[3]: [110.0, 2.5],
            q_dates[4]: [105.0, 2.0],
            q_dates[5]: [100.0, 2.0],
            q_dates[6]: [100.0, 1.8],
        },
        index=["Total Revenue", "Diluted EPS"],
    )
    q_cashflow = pd.DataFrame(
        {
            q_dates[0]: [-999_999.0],  # FUTURE poison negative FCF
            q_dates[1]: [30.0],
            q_dates[2]: [25.0],
            q_dates[3]: [25.0],
            q_dates[4]: [20.0],
            q_dates[5]: [15.0],
            q_dates[6]: [14.0],
        },
        index=["Free Cash Flow"],
    )
    # Earnings dates: 2024-07-15 is FUTURE (+999%), 2024-05-01 is ALLOWED (+12.5%)
    earnings_dates = pd.DataFrame(
        {
            "EPS Estimate": [1.0, 2.0],
            "Reported EPS": [10.99, 2.25],
            "Surprise(%)": [999.0, 12.5],
        },
        index=pd.DatetimeIndex(["2024-07-15", "2024-05-01"]),
    )
    # Insider transactions: 2024-07-05 sale is FUTURE (must be ignored), 2024-05-10 purchase is ALLOWED
    insider_tx = pd.DataFrame(
        {
            "Start Date": [pd.Timestamp("2024-07-05"), pd.Timestamp("2024-05-10")],
            "Text": ["Sale at price 900", "Purchase at price 150"],
            "Shares": [500_000, 10_000],
        }
    )

    mock_ticker = SimpleNamespace(
        quarterly_income_stmt=q_income,
        quarterly_cashflow=q_cashflow,
        earnings_dates=earnings_dates,
        insider_transactions=insider_tx,
    )

    # Prices spanning 2023-01-02 through late 2024 (includes post-T0 prices that must be ignored)
    prices_df = _make_prices_df(start_date="2023-01-02", n_days=450, start_price=100.0, daily_step=0.25)

    snap = fetch_point_in_time_fundamentals(
        ticker="TEST_US",
        market="US",
        eval_date="2024-06-30",
        prices_df=prices_df,
        ticker_obj=mock_ticker,
    )

    # Verify zero leakage from 2024-06-30 / 2024-07-15 / 2024-07-05
    assert snap.latest_revenue_yoy == pytest.approx(0.30, abs=1e-4)
    assert snap.revenue_acceleration == pytest.approx(0.10, abs=1e-4)
    # TTM FCF = 30 + 25 + 25 + 20 = 100.0 (not poisoned by -999999)
    assert snap.free_cash_flow_ttm == pytest.approx(100.0)
    # TTM Rev = 130 + 120 + 110 + 105 = 465.0 -> FCF margin = 100 / 465 = 0.2151
    assert snap.fcf_margin == pytest.approx(100.0 / 465.0, abs=1e-3)
    assert snap.fcf_is_positive_and_growing is True
    assert snap.earnings_surprise_pct == pytest.approx(12.5)
    assert snap.ttm_pe_at_t0 is not None and snap.ttm_pe_at_t0 > 0.0
    assert snap.pe_1y_percentile is not None and 0.0 <= snap.pe_1y_percentile <= 100.0
    assert snap.ma200_extension_pct is not None and snap.ma200_extension_pct > 0.0
    # Future 2024-07-05 sale was excluded -> insider_net_sell_90d_flag must be False
    assert snap.insider_net_sell_90d_flag is False


def test_missing_fundamentals_for_etf_returns_safe_nones():
    """ETF / missing financial statements gracefully return None fields without raising."""
    empty_ticker = SimpleNamespace(
        quarterly_income_stmt=pd.DataFrame(),
        quarterly_cashflow=pd.DataFrame(),
        earnings_dates=pd.DataFrame(),
        insider_transactions=pd.DataFrame(),
    )
    snap = fetch_point_in_time_fundamentals(
        ticker="SPY",
        market="US",
        eval_date="2024-06-30",
        prices_df=pd.DataFrame(),
        ticker_obj=empty_ticker,
    )
    assert snap.latest_revenue_yoy is None
    assert snap.free_cash_flow_ttm is None
    assert snap.ttm_pe_at_t0 is None
    assert snap.ma200_extension_pct is None
    assert snap.insider_net_sell_90d_flag is None


@pytest.mark.asyncio
async def test_multi_pillar_anti_chasing_downgrades_overheated_strong_to_moderate():
    """2. Strong FCF + revenue acceleration BUT P/E 96th pct & +42% 200MA -> downgraded to MODERATE (not STRONG or WEAK)."""
    start = date(2025, 1, 2)
    prices = [
        PricePoint(
            date=(start + timedelta(days=i)).isoformat(),
            open=700.0 + i,
            high=705.0 + i,
            low=695.0 + i,
            close=700.0 + i,
            volume=1_000_000,
        )
        for i in range(65)
    ]
    overheated_fundamentals = PointInTimeFundamentals(
        latest_revenue_yoy=0.36,
        revenue_acceleration=0.08,
        free_cash_flow_ttm=None,  # de-identified
        fcf_margin=0.22,
        fcf_is_positive_and_growing=True,
        earnings_surprise_pct=12.5,
        ttm_pe_at_t0=95.0,
        pe_1y_percentile=96.0,  # > 90% extreme valuation
        ma200_extension_pct=0.42,  # > +35% overheated extension
        insider_net_sell_90d_flag=False,
    )
    bundle = StockRawBundle(
        ticker="ASSET_01",
        name="目標公司 (ASSET_01)",
        market="US",
        prices=prices,
        news_snippets=["[[YEAR]-06-15] [TIER1_INSTITUTIONAL] 目標公司 (ASSET_01) 單季營收年增 36% 優於預期。"],
        fundamentals=overheated_fundamentals,
    )
    quant = QuantCheckResult(
        ticker="ASSET_01",
        market="US",
        sample_days=252,
        annualized_log_return=0.48,
        annualized_volatility=0.20,
        t_statistic=3.6,
        p_value=0.0002,
        sharpe_ratio=2.2,
        max_drawdown=-0.08,
        is_statistically_submartingale=True,
        quant_score=92.0,
    )

    # Simulate an LLM that blindly outputs STRONG despite extreme valuation & 200MA overheating
    mock_payload = {
        "ticker": "ASSET_01",
        "news_audits": [
            {
                "title": "目標公司 (ASSET_01) 單季營收年增 36% 優於預期",
                "source_tier": "TIER1_INSTITUTIONAL",
                "content_type": "OBJECTIVE_FACT",
                "extracted_facts": ["單季營收年增 36% 優於預期"],
                "manipulation_or_bias_flag": False,
            }
        ],
        "drift_continuation_score": 9,
        "ai_drift_score": 88.0,
        "pillar_scores": {
            "fundamental_quality_score": 95.0,
            "expectation_news_score": 90.0,
            "valuation_margin_score": 40.0,
            "crowding_extension_score": 35.0,
            "weighted_ai_score": 73.5,
        },
        "fundamental_catalysts": ["營收年增 36% 且增速加速", "自由現金流為正且成長"],
        "structural_risks": ["短期漲幅已大"],
        "submartingale_verdict": "STRONG",
        "reasoning_summary": "基本面與自由現金流強勁，動能延續性高。",
    }
    mock_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(mock_payload, ensure_ascii=False)))]
    )

    with patch("engines.ai_evaluator.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_llm:
        report = await evaluate_and_build_report(bundle=bundle, quant=quant)

    # Verify prompt injected Point-in-Time Fundamentals ratios/percentiles
    system_prompt = mock_llm.call_args.kwargs["messages"][0]["content"]
    assert "96.0%" in system_prompt
    assert "+42.00%" in system_prompt

    # Anti-chasing guardrail downgrades blind STRONG -> MODERATE (not STRONG, not WEAK)
    assert report.ai_eval.submartingale_verdict == "MODERATE"
    assert report.ai_eval.drift_continuation_score <= 7
    assert report.ai_eval.ai_drift_score is not None and report.ai_eval.ai_drift_score <= 75.0
    assert any("估值壓縮" in r or "過熱" in r for r in report.ai_eval.structural_risks)
    assert report.fundamentals is not None


def test_longest_first_company_name_masking_no_prefix_residue():
    """3. 'Eli Lilly and Company (LLY)' and 'Eli Lilly' must be 100% masked with zero residue."""
    text = (
        "Eli Lilly and Company (NYSE: LLY) surged after Eli Lilly and Company beat Q1 estimates. "
        "Analysts covering Eli Lilly expect Lilly to maintain growth in 2024."
    )
    # Test BOTH when caller passes full name AND when caller passes short name
    for passed_name in ("Eli Lilly and Company", "Eli Lilly"):
        masked = anonymize_text(text, ticker="LLY", name=passed_name, alias="ASSET_02")
        assert "Eli Lilly and Company" not in masked
        assert "Eli Lilly" not in masked
        assert "Lilly" not in masked
        assert "LLY" not in masked
        assert "and Company" not in masked
        assert "目標公司 (ASSET_02)" in masked
        # Ensure no double-prefix residue like "Eli Lilly and Company 目標公司 (ASSET_02)"
        assert "Company 目標公司" not in masked


def test_financial_media_tier_classification_and_historical_recall():
    """Verify yahoo/marketwatch/seekingalpha/forbes/barrons are tiered and recalled in historical search."""
    assert classify_source_tier("https://www.barrons.com/articles/costco-stock") == "TIER1_INSTITUTIONAL"
    assert classify_source_tier("https://www.marketwatch.com/story/costco-earnings") == "TIER1_INSTITUTIONAL"
    assert classify_source_tier("https://finance.yahoo.com/news/costcos-cost-q3-earnings-top-133800441.html") == "TIER2_FINANCIAL_MEDIA"
    assert classify_source_tier("https://www.forbes.com/sites/greatspeculations/costco/") == "TIER2_FINANCIAL_MEDIA"
    assert classify_source_tier("https://seekingalpha.com/news/4111111-costco-earnings") == "TIER2_FINANCIAL_MEDIA"

    mock_client = MagicMock()
    mock_client.search.side_effect = [
        {
            "results": [
                {
                    "url": "https://finance.yahoo.com/news/costcos-cost-q3-earnings-top-133800441.html",
                    "title": "Costco's (COST) Q3 Earnings Top, Comparable Sales Rise 6.6%",
                    "published_date": None,  # Tavily topic='general' omits published_date
                    "content": "Comparable sales rose 6.6% YoY.",
                }
            ]
        },
        {"results": []},
    ]
    snippets = fetch_historical_blind_news(
        ticker="COST",
        name="Costco Wholesale Corporation",
        market="US",
        eval_date="2024-06-30",
        alias="ASSET_01",
        client=mock_client,
    )
    # Strict zero-lookahead policy: undated articles without explicit date in URL/text are dropped
    assert len(snippets) == 0
