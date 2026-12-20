"""Unit tests for Fact vs. Opinion Triaging (epistemic news filter), source tiers, and name masking."""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import pytest

from engines.ai_evaluator import evaluate_and_build_report
from engines.backtester import BacktestConfig, anonymize_text, run_backtest
from models.schemas import (
    AgentEvaluationResult,
    FinalStockReport,
    NewsAuditItem,
    PricePoint,
    QuantCheckResult,
    StockRawBundle,
)
from services.web_searcher import classify_source_tier


def _make_dummy_bundle(
    ticker: str = "LLY",
    name: str = "Eli Lilly and Company",
    news_snippets: list[str] | None = None,
) -> StockRawBundle:
    start = date(2025, 1, 2)
    prices = [
        PricePoint(
            date=(start + timedelta(days=i)).isoformat(),
            open=700.0 + i * 0.5,
            high=705.0 + i * 0.5,
            low=695.0 + i * 0.5,
            close=700.0 + i * 0.5,
            volume=1_000_000,
        )
        for i in range(65)
    ]
    return StockRawBundle(
        ticker=ticker,
        name=name,
        market="US",
        prices=prices,
        news_snippets=news_snippets or [],
    )


def _make_quant(ticker: str = "LLY", quant_score: float = 88.0) -> QuantCheckResult:
    return QuantCheckResult(
        ticker=ticker,
        market="US",
        sample_days=252,
        annualized_log_return=0.34,
        annualized_volatility=0.18,
        t_statistic=3.05,
        p_value=0.0012,
        sharpe_ratio=1.72,
        max_drawdown=-0.09,
        is_statistically_submartingale=True,
        quant_score=quant_score,
    )


def _mock_llm_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False)))]
    )


def test_classify_source_tier_institutional_vs_opinion_blogs():
    """Verify domain classification for Tier-1 institutional outlets vs Tier-2 opinion blogs."""
    tier1_urls = [
        "https://www.reuters.com/business/healthcare-pharmaceuticals/lilly-earnings-2026/",
        "https://www.bloomberg.com/news/articles/2026-12-01/costco-sales",
        "https://www.wsj.com/markets/stocks/nvda-guidance",
        "https://www.cnbc.com/2026/12/02/fed-rates.html",
        "https://www.sec.gov/Archives/edgar/data/59478/000005947826000010/lly-10q.htm",
        "https://news.cnyes.com/news/id/5678901",
        "https://money.udn.com/money/story/5612/8123456",
        "https://www.ctee.com.tw/news/20261205700123-430201",
        "https://mops.twse.com.tw/mops/web/t05sr01_1",
    ]
    for url in tier1_urls:
        assert classify_source_tier(url) == "TIER1_INSTITUTIONAL", f"Expected TIER1 for {url}"

    tier2_urls = [
        "https://investorplace.com/2026/12/3-stocks-about-to-crash/",
        "https://www.fool.com/investing/2024/05/31/why-costco-stock-pulled-back-today/",
        "https://www.zacks.com/stock/news/2345678/is-lly-a-buy",
    ]
    for url in tier2_urls:
        assert classify_source_tier(url) == "TIER2_OPINION_BLOG", f"Expected TIER2 for {url}"

    assert classify_source_tier("https://random-blog.example.org/post") == "UNKNOWN"
    assert classify_source_tier("") == "UNKNOWN"


def test_anonymize_text_masks_full_and_short_company_name_variants():
    """Verify 'Eli Lilly and Company', 'Eli Lilly', 'Lilly', and 'LLY' are all completely masked."""
    raw = (
        "Eli Lilly and Company (LLY) rallied in 2025 after Eli Lilly reported strong GLP-1 sales; "
        "analysts said Lilly could sustain momentum above $850.00."
    )
    masked = anonymize_text(raw, ticker="LLY", name="Eli Lilly and Company", alias="ASSET_X")

    assert "Eli Lilly and Company" not in masked
    assert "Eli Lilly" not in masked
    assert "Lilly" not in masked
    assert "LLY" not in masked
    assert "2025" not in masked
    assert "$850.00" not in masked
    assert masked.count("目標公司 (ASSET_X)") >= 3


@pytest.mark.asyncio
async def test_epistemic_filter_isolates_sensational_clickbait_to_neutral():
    """Sensational clickbait with zero objective facts must be flagged SUBJECTIVE_OPINION and isolated to NEUTRAL."""
    bundle = _make_dummy_bundle(
        ticker="LLY",
        name="Eli Lilly and Company",
        news_snippets=[
            "[2026-12-10] [TIER2_OPINION_BLOG] 暴跌預警！這檔明星股即將崩盤，投資人快逃？：某匿名專欄作者認為股價漲多必跌，但全文未提供任何財報或訂單數據。"
        ],
    )
    quant = _make_quant(ticker="LLY", quant_score=88.0)

    # Even if an LLM mistakenly tries to emit BROKEN/WEAK from clickbait, our epistemic guardrail
    # must isolate all-subjective-noise audits to NEUTRAL and preserve pure quant_score.
    mock_resp = _mock_llm_response(
        {
            "ticker": "LLY",
            "news_audits": [
                {
                    "title": "暴跌預警！這檔明星股即將崩盤，投資人快逃？",
                    "source_tier": "TIER2_OPINION_BLOG",
                    "content_type": "SUBJECTIVE_OPINION",
                    "extracted_facts": [],
                    "manipulation_or_bias_flag": True,
                }
            ],
            "drift_continuation_score": 2,
            "fundamental_catalysts": [],
            "structural_risks": ["專欄警告股價可能回檔"],
            "submartingale_verdict": "BROKEN",
            "reasoning_summary": "專欄預測可能崩盤。",
        }
    )

    with patch("engines.ai_evaluator.litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
        report = await evaluate_and_build_report(bundle=bundle, quant=quant)

    assert len(report.ai_eval.news_audits) == 1
    audit = report.ai_eval.news_audits[0]
    assert audit.source_tier == "TIER2_OPINION_BLOG"
    assert audit.content_type == "SUBJECTIVE_OPINION"
    assert audit.manipulation_or_bias_flag is True
    assert audit.extracted_facts == []

    # Epistemic guardrail isolates subjective noise -> NEUTRAL verdict & pure quant_score preserved
    assert report.ai_eval.submartingale_verdict == "NEUTRAL"
    assert report.ai_eval.drift_continuation_score == 5
    assert report.final_composite_score == 88.0


def test_backtest_trade_record_preserves_news_audits():
    """Verify BacktestTradeRecord stores per-article NewsAuditItem list from AI evaluation."""
    n_days = 540
    rng = np.random.default_rng(4)
    dt = 1.0 / 252.0
    daily_r = rng.normal(loc=0.34 * dt, scale=0.10 * np.sqrt(dt), size=n_days - 1)
    bdates = pd.bdate_range(start="2024-01-02", periods=n_days)
    closes = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(daily_r)]))
    bundle = StockRawBundle(
        ticker="LLY",
        name="Eli Lilly and Company",
        market="US",
        prices=[
            PricePoint(
                date=d.strftime("%Y-%m-%d"),
                open=float(c) * 0.998,
                high=float(c) * 1.005,
                low=float(c) * 0.995,
                close=float(c),
                volume=100_000,
            )
            for d, c in zip(bdates, closes)
        ],
    )

    sample_audits = [
        NewsAuditItem(
            title="目標公司 (ASSET_01) Q3 營收年增 28% 並上調全年指引",
            source_tier="TIER1_INSTITUTIONAL",
            content_type="OBJECTIVE_FACT",
            extracted_facts=["Q3 營收年增 28%", "上調全年營收指引"],
            manipulation_or_bias_flag=False,
        ),
        NewsAuditItem(
            title="為何某分析師覺得目標公司 (ASSET_01) 漲太快",
            source_tier="TIER2_OPINION_BLOG",
            content_type="SUBJECTIVE_OPINION",
            extracted_facts=[],
            manipulation_or_bias_flag=True,
        ),
    ]

    async def _fake_eval(bundle: StockRawBundle, quant: QuantCheckResult) -> FinalStockReport:
        ai_eval = AgentEvaluationResult(
            ticker=bundle.ticker,
            news_audits=sample_audits,
            drift_continuation_score=9,
            fundamental_catalysts=["Q3 營收年增 28%"],
            structural_risks=[],
            submartingale_verdict="STRONG",
            reasoning_summary="一級權威財報數據確認營收強勁成長，已忽略二級專欄主觀評論。",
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
        tickers=["LLY"],
        market="US",
        evaluation_dates=["2025-03-31"],
        holding_days=126,
        enable_ai_blind_test=True,
    )

    with (
        patch(
            "engines.backtester.fetch_historical_blind_news",
            return_value=[
                "[[YEAR]-03-20] [TIER1_INSTITUTIONAL] 目標公司 (ASSET_01) Q3 營收年增 28%",
                "[[YEAR]-03-22] [TIER2_OPINION_BLOG] 為何某分析師覺得目標公司 (ASSET_01) 漲太快",
            ],
        ),
        patch("engines.backtester.evaluate_and_build_report", new=AsyncMock(side_effect=_fake_eval)),
    ):
        report = run_backtest(
            config=cfg,
            historical_bundles={"LLY": bundle},
            reference_today=date(2026, 12, 13),
        )

    assert len(report.records) == 1
    rec = report.records[0]
    assert len(rec.news_audits) == 2
    assert rec.news_audits[0].source_tier == "TIER1_INSTITUTIONAL"
    assert rec.news_audits[0].content_type == "OBJECTIVE_FACT"
    assert rec.news_audits[1].content_type == "SUBJECTIVE_OPINION"
    assert rec.news_audits[1].manipulation_or_bias_flag is True
