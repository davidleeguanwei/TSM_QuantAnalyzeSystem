"""Unit tests for Stage 3 LangGraph AI evaluator (engines/ai_evaluator.py)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from engines.ai_evaluator import (
    build_final_report,
    evaluate_and_build_report,
    evaluate_stock_ai,
)
from models.schemas import (
    AgentEvaluationResult,
    PricePoint,
    QuantCheckResult,
    StockRawBundle,
)


def _make_dummy_bundle(
    ticker: str = "2330.TW",
    name: str = "台積電",
    news_snippets: list[str] | None = None,
) -> StockRawBundle:
    start = date(2025, 1, 2)
    prices = [
        PricePoint(
            date=(start + timedelta(days=i)).isoformat(),
            open=100.0 + i * 0.2,
            high=101.0 + i * 0.2,
            low=99.0 + i * 0.2,
            close=100.0 + i * 0.2,
            volume=50_000,
        )
        for i in range(65)
    ]
    return StockRawBundle(
        ticker=ticker,
        name=name,
        market="TW",
        prices=prices,
        news_snippets=news_snippets or [],
    )


def _make_quant_result(ticker: str = "2330.TW", quant_score: float = 85.0) -> QuantCheckResult:
    return QuantCheckResult(
        ticker=ticker,
        market="TW",
        sample_days=252,
        annualized_log_return=0.32,
        annualized_volatility=0.18,
        t_statistic=2.95,
        p_value=0.0018,
        sharpe_ratio=1.69,
        max_drawdown=-0.11,
        is_statistically_submartingale=True,
        quant_score=quant_score,
    )


def _mock_llm_response(payload: dict | str) -> SimpleNamespace:
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


@pytest.mark.asyncio
async def test_positive_catalyst_continuation():
    """1. High quant_score (85) + strong earnings news -> STRONG verdict & score >= 8."""
    bundle = _make_dummy_bundle(
        ticker="2330.TW",
        name="台積電",
        news_snippets=["[2026-12-10] 台積電營收創歷史新高：法說會上調全年財測，AI 先進封裝需求強勁。"],
    )
    quant = _make_quant_result(ticker="2330.TW", quant_score=85.0)

    mock_resp = _mock_llm_response(
        {
            "ticker": "2330.TW",
            "drift_continuation_score": 9,
            "fundamental_catalysts": ["單月營收創歷史新高", "法說會上調全年財測與資本支出指引"],
            "structural_risks": ["高基期下短期毛利率波動風險"],
            "submartingale_verdict": "STRONG",
            "reasoning_summary": "基本面動能支撐正向漂移，AI 先進製程訂單能見度高，未來六個月期望值延續性高。",
        }
    )

    with patch("engines.ai_evaluator.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_llm:
        report = await evaluate_and_build_report(bundle=bundle, quant=quant)

    assert report.ai_eval.submartingale_verdict == "STRONG"
    assert report.ai_eval.drift_continuation_score >= 8
    # 1.0 * (0.5 * 85.0 + 0.5 * 90.0) = 87.5
    assert report.final_composite_score == 87.5

    # Verify temperature=0.1 and grounded context passed into LLM
    call_kwargs = mock_llm.call_args.kwargs
    assert call_kwargs["temperature"] == 0.1
    system_msg = call_kwargs["messages"][0]["content"]
    assert "營收創歷史新高" in system_msg
    assert "85.0 / 100" in system_msg


@pytest.mark.asyncio
async def test_structural_break_veto_and_penalty():
    """2. High quant_score (92) + major customer loss -> BROKEN verdict, score <= 3, and 0.5x penalty."""
    bundle = _make_dummy_bundle(
        ticker="2330.TW",
        name="測試科技",
        news_snippets=["[2026-12-11] 重大利空：失去最大客戶訂單，下季營收預估腰斬。"],
    )
    quant = _make_quant_result(ticker="2330.TW", quant_score=92.0)

    mock_resp = _mock_llm_response(
        {
            "ticker": "2330.TW",
            "drift_continuation_score": 2,
            "fundamental_catalysts": [],
            "structural_risks": ["失去最大核心客戶訂單", "下季營收預估腰斬，基本面出現結構性破壞"],
            "submartingale_verdict": "BROKEN",
            "reasoning_summary": "雖歷史統計顯著，但核心大客戶掉單與營收腰斬構成結構性體制轉變，正向漂移基礎已遭破壞。",
        }
    )

    with patch("engines.ai_evaluator.litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
        ai_eval = await evaluate_stock_ai(bundle=bundle, quant=quant)
        report = build_final_report(bundle=bundle, quant=quant, ai_eval=ai_eval)

    assert ai_eval.submartingale_verdict == "BROKEN"
    assert ai_eval.drift_continuation_score <= 3
    # 0.5 * (0.5 * 92.0 + 0.5 * 20.0) = 0.5 * 56.0 = 28.0
    assert report.final_composite_score == 28.0


@pytest.mark.asyncio
async def test_guardrail_self_correction_for_prohibited_term_and_schema_error():
    """3. Prohibited phrase ('保證上漲') and missing schema fields trigger automatic retry loop."""
    bundle = _make_dummy_bundle(
        ticker="NVDA",
        name="NVIDIA",
        news_snippets=["[2026-12-12] Strong data center revenue growth."],
    )
    quant = _make_quant_result(ticker="NVDA", quant_score=88.0)

    # Attempt 1: schema error (missing required fields)
    bad_schema_resp = _mock_llm_response({"ticker": "NVDA", "drift_continuation_score": 8})
    # Attempt 2: valid schema, but contains prohibited compliance phrase "保證上漲"
    prohibited_resp = _mock_llm_response(
        {
            "ticker": "NVDA",
            "drift_continuation_score": 8,
            "fundamental_catalysts": ["資料中心營收持續成長"],
            "structural_risks": ["估值偏高"],
            "submartingale_verdict": "STRONG",
            "reasoning_summary": "基本面極強，未來半年保證上漲，投資人可積極布局。",
        }
    )
    # Attempt 3: compliant and valid
    valid_resp = _mock_llm_response(
        {
            "ticker": "NVDA",
            "drift_continuation_score": 8,
            "fundamental_catalysts": ["資料中心營收持續成長"],
            "structural_risks": ["估值偏高與競爭加劇"],
            "submartingale_verdict": "STRONG",
            "reasoning_summary": "資料中心需求強勁，基本面動能支撐正向漂移，期望值延續性高。",
        }
    )

    mock_llm = AsyncMock(side_effect=[bad_schema_resp, prohibited_resp, valid_resp])
    with patch("engines.ai_evaluator.litellm.acompletion", new=mock_llm):
        result = await evaluate_stock_ai(bundle=bundle, quant=quant, max_retries=3)

    assert mock_llm.await_count == 3
    assert isinstance(result, AgentEvaluationResult)
    assert result.submartingale_verdict == "STRONG"
    assert "保證上漲" not in result.reasoning_summary

    # Verify the second and third calls received validation feedback messages
    third_call_messages = mock_llm.call_args_list[2].kwargs["messages"]
    assert any("保證上漲" in m["content"] for m in third_call_messages if m["role"] == "user")


@pytest.mark.asyncio
async def test_graceful_fallback_after_max_retries():
    """When all 3 retries fail, evaluator returns neutral fallback preserving pure quant_score."""
    bundle = _make_dummy_bundle(ticker="2330.TW", name="台積電")
    quant = _make_quant_result(ticker="2330.TW", quant_score=80.0)

    always_bad = _mock_llm_response("not valid json at all")
    mock_llm = AsyncMock(return_value=always_bad)

    with patch("engines.ai_evaluator.litellm.acompletion", new=mock_llm):
        report = await evaluate_and_build_report(bundle=bundle, quant=quant, max_retries=3)

    assert mock_llm.await_count == 3
    assert report.ai_eval.submartingale_verdict != "WEAK"
    assert report.ai_eval.reasoning_summary.startswith("AI 評估服務暫時無法回應，僅保留量化檢定分數。")
    assert "錯誤摘要：" in report.ai_eval.reasoning_summary
    # Fallback must preserve pure quant_score (80.0), NEVER penalize with 50-point WEAK blend (65.0)
    assert report.final_composite_score == 80.0
