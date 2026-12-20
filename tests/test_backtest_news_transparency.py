"""Unit and live integration tests for AI blind-test news transparency and no-news guardrails."""

from __future__ import annotations

import re
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

from config import settings
from engines.backtester import (
    BacktestConfig,
    BacktestTradeRecord,
    _execute_historical_tavily_search,
    fetch_historical_blind_news,
    run_backtest,
)
from models.schemas import (
    AgentEvaluationResult,
    FinalStockReport,
    PricePoint,
    QuantCheckResult,
    StockRawBundle,
)


def _make_strong_history_bundle(ticker: str = "STRONG_CO", name: str = "Strong Corp") -> StockRawBundle:
    """Create a 2-year synthetic strong Submartingale bundle for point-in-time backtesting."""
    n_days = 540
    rng = np.random.default_rng(4)
    dt = 1.0 / 252.0
    daily_r = rng.normal(loc=0.34 * dt, scale=0.10 * np.sqrt(dt), size=n_days - 1)
    bdates = pd.bdate_range(start="2024-01-02", periods=n_days)
    closes = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(daily_r)]))
    prices = [
        PricePoint(
            date=d.strftime("%Y-%m-%d"),
            open=float(c) * 0.998,
            high=float(c) * 1.005,
            low=float(c) * 0.995,
            close=float(c),
            volume=100_000,
        )
        for d, c in zip(bdates, closes)
    ]
    return StockRawBundle(
        ticker=ticker,
        name=name,
        market="US",
        prices=prices,
        news_snippets=[],
    )


def test_historical_tavily_search_uses_general_topic():
    """Verify _execute_historical_tavily_search queries Tavily with topic='general'."""
    mock_client = MagicMock()
    mock_client.search.return_value = {"results": []}

    _execute_historical_tavily_search(
        client=mock_client,
        query="COST Costco earnings",
        start_date="2024-05-31",
        end_date="2024-06-30",
        max_results=4,
    )

    kwargs = mock_client.search.call_args.kwargs
    assert kwargs["topic"] == "general"
    assert kwargs["start_date"] == "2024-05-31"
    assert kwargs["end_date"] == "2024-06-30"


def test_backtest_trade_record_records_news_count_and_ai_reasoning():
    """1. BacktestTradeRecord accurately records news_count, masked previews, and ai_reasoning."""
    bundle = _make_strong_history_bundle("WIN_CO", "Winner Corp")
    mock_snippets = [
        "[[YEAR]-03-18] 目標公司 (ASSET_01) 單季營收創歷史新高：雲端與會員收入同步成長。",
        "[[YEAR]-03-25] 目標公司 (ASSET_01) 上調全年毛利率指引：成本控管優於市場預期。",
    ]
    expected_reasoning = "兩篇公開財報新聞顯示營收與毛利率同步擴張，正向漂移具備高度延續性。"

    async def _fake_eval(bundle: StockRawBundle, quant: QuantCheckResult) -> FinalStockReport:
        ai_eval = AgentEvaluationResult(
            ticker=bundle.ticker,
            drift_continuation_score=9,
            fundamental_catalysts=["單季營收創歷史新高", "全年毛利率指引上調"],
            structural_risks=["短期評價面偏高"],
            submartingale_verdict="STRONG",
            reasoning_summary=expected_reasoning,
        )
        return FinalStockReport(
            ticker=bundle.ticker,
            name=bundle.name,
            market=bundle.market,
            quant=quant,
            ai_eval=ai_eval,
            final_composite_score=round(0.5 * quant.quant_score + 0.5 * 90.0, 2),
        )

    cfg = BacktestConfig(
        tickers=["WIN_CO"],
        market="US",
        evaluation_dates=["2025-03-31"],
        holding_days=126,
        enable_ai_blind_test=True,
    )

    with (
        patch("engines.backtester.fetch_historical_blind_news", return_value=mock_snippets),
        patch("engines.backtester.evaluate_and_build_report", new=AsyncMock(side_effect=_fake_eval)),
    ):
        report = run_backtest(
            config=cfg,
            historical_bundles={"WIN_CO": bundle},
            reference_today=date(2026, 12, 13),
        )

    assert len(report.records) == 1
    rec: BacktestTradeRecord = report.records[0]
    assert rec.news_count == 2
    assert rec.news_snippets_preview == mock_snippets
    assert rec.ai_verdict == "STRONG"
    assert rec.ai_reasoning == expected_reasoning


def test_no_news_neutral_guardrail_prevents_weak_penalty():
    """2. When news_count == 0, skip LLM blind-guessing, avoid WEAK penalty, and preserve quant score."""
    bundle = _make_strong_history_bundle("QUIET_CO", "Quiet Corp")
    mock_ai = AsyncMock()

    cfg = BacktestConfig(
        tickers=["QUIET_CO"],
        market="US",
        evaluation_dates=["2025-03-31"],
        holding_days=126,
        enable_ai_blind_test=True,
    )

    with (
        patch("engines.backtester.fetch_historical_blind_news", return_value=[]),
        patch("engines.backtester.evaluate_and_build_report", new=mock_ai),
    ):
        report = run_backtest(
            config=cfg,
            historical_bundles={"QUIET_CO": bundle},
            reference_today=date(2026, 12, 13),
        )

    # LLM must NOT be called when there are zero valid historical news articles
    assert mock_ai.await_count == 0
    assert len(report.records) == 1

    rec = report.records[0]
    assert rec.news_count == 0
    assert rec.news_snippets_preview == []
    assert rec.ai_verdict != "WEAK"
    assert rec.ai_verdict is None
    # Original quantitative trend score must not be dragged down by a 50-point WEAK penalty
    assert rec.final_composite_score == pytest.approx(rec.quant_score)
    assert "無新聞" in rec.ai_reasoning
    # Qualifying quant stock remains included in hybrid group without being falsely vetoed
    assert report.hybrid_signals == 1


def test_ai_service_failure_fallback_preserves_pure_quant_score():
    """Fallback on LLM failure must preserve pure quant_score, avoid WEAK, and include error summary."""
    bundle = _make_strong_history_bundle("ERR_CO", "Error Corp")
    mock_snippets = ["[[YEAR]-03-20] 目標公司 (ASSET_01) 營收穩健成長。"]

    cfg = BacktestConfig(
        tickers=["ERR_CO"],
        market="US",
        evaluation_dates=["2025-03-31"],
        holding_days=126,
        enable_ai_blind_test=True,
    )

    with (
        patch("engines.backtester.fetch_historical_blind_news", return_value=mock_snippets),
        patch(
            "engines.ai_evaluator.litellm.acompletion",
            new=AsyncMock(side_effect=RuntimeError("Simulated Gemini 503 outage")),
        ),
    ):
        report = run_backtest(
            config=cfg,
            historical_bundles={"ERR_CO": bundle},
            reference_today=date(2026, 12, 13),
        )

    assert len(report.records) == 1
    rec = report.records[0]
    assert rec.news_count == 1
    assert rec.ai_verdict != "WEAK"
    assert rec.ai_verdict is None
    assert rec.final_composite_score == pytest.approx(rec.quant_score)
    assert "RuntimeError" in rec.ai_reasoning
    assert "AI 評估服務暫時無法回應" in rec.ai_reasoning


def test_live_tavily_historical_blind_news_costco_2024_06_30():
    """3. Live integration test: fetch COST historical blind news at T0=2024-06-30 via real Tavily API."""
    load_dotenv()
    api_key = settings.TAVILY_API_KEY
    if not api_key or api_key == "your_tavily_api_key_here":
        pytest.skip("TAVILY_API_KEY not configured in .env")

    snippets = fetch_historical_blind_news(
        ticker="COST",
        name="Costco",
        market="US",
        eval_date="2024-06-30",
        alias="ASSET_X",
        api_key=api_key,
    )

    print(f"\n[Live Tavily Integration] COST @ 2024-06-30 -> fetched {len(snippets)} masked news snippets:")
    for idx, snippet in enumerate(snippets, start=1):
        title_preview = snippet.split("：", 1)[0]
        print(f"  {idx}. {title_preview}")

    assert len(snippets) > 0, "Expected non-empty historical blind news for COST at 2024-06-30"

    for snippet in snippets:
        # Entity & ticker must be masked (no lookahead identity leakage)
        assert "costco" not in snippet.lower()
        assert not re.search(r"(?<![A-Za-z0-9])COST(?![A-Za-z0-9])", snippet, flags=re.IGNORECASE)
        # Years must be masked (no 2024/2025/2026 leakage)
        assert "2024" not in snippet
        assert "2025" not in snippet
        assert "2026" not in snippet
        assert "[YEAR]" in snippet
