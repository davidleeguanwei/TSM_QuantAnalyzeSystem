"""Stage 3 AI Agent evaluation state machine using LangGraph and LiteLLM."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

import numpy as np

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from langgraph.graph import END, StateGraph
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import BASE_DIR, settings
from models.schemas import (
    AgentEvaluationResult,
    FinalStockReport,
    NewsAuditItem,
    PillarScoreBreakdown,
    PointInTimeFundamentals,
    QuantCheckResult,
    StockRawBundle,
)

# Propagate GEMINI_API_KEY from pydantic-settings (.env) into os.environ for LiteLLM
if settings.GEMINI_API_KEY and not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = settings.GEMINI_API_KEY

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE_PATH = BASE_DIR / "prompts" / "submartingale_eval.md"
MAX_RETRIES = 3
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_CONCURRENCY = 1  # Free-tier API RPM friendly
DEFAULT_REQUEST_INTERVAL_SECONDS = 1.0  # Minimum spacing between LLM API calls
FALLBACK_REASONING_PREFIX = "AI 評估服務暫時無法回應，僅保留量化檢定分數。"

_TRANSIENT_LLM_ERRORS: Tuple[type[BaseException], ...] = (
    litellm.RateLimitError,
    litellm.ServiceUnavailableError,
    litellm.Timeout,
    litellm.APIConnectionError,
)

PROHIBITED_TERMS: Tuple[str, ...] = (
    "保證上漲",
    "保證獲利",
    "必買",
    "穩賺不賠",
    "強烈建議買進",
    "絕對上漲",
    "包賺",
)

# Module-level semaphore & timestamp throttling concurrent LLM requests (free-tier RPM friendly)
_LLM_SEMAPHORE = asyncio.Semaphore(DEFAULT_MAX_CONCURRENCY)
_LAST_LLM_CALL_TS: float = 0.0


class EvaluatorState(TypedDict, total=False):
    """LangGraph state for the 3-node Submartingale AI evaluation workflow."""

    bundle: StockRawBundle
    quant: QuantCheckResult
    model: str
    temperature: float
    max_retries: int
    retry_count: int
    system_prompt: str
    messages: List[Dict[str, str]]
    raw_response: str
    validation_error: Optional[str]
    result: Optional[AgentEvaluationResult]
    is_valid: bool


def load_prompt_template(path: Path = PROMPT_TEMPLATE_PATH) -> str:
    """Load the runtime system prompt template from prompts/submartingale_eval.md."""
    return path.read_text(encoding="utf-8")


def _strip_markdown_fences(text: str) -> str:
    """Remove optional ```json ... ``` wrappers from LLM output."""
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _find_prohibited_terms(eval_result: AgentEvaluationResult) -> List[str]:
    """Scan all text fields of AgentEvaluationResult for non-compliant investment phrases."""
    combined_text = " ".join(
        [
            eval_result.reasoning_summary,
            *eval_result.fundamental_catalysts,
            *eval_result.structural_risks,
        ]
    )
    return [term for term in PROHIBITED_TERMS if term in combined_text]


PILLAR_BASE_WEIGHTS: Dict[str, float] = {
    "fundamental_quality_score": 0.35,
    "expectation_news_score": 0.30,
    "valuation_margin_score": 0.20,
    "crowding_extension_score": 0.15,
}


def compute_dynamic_pillar_weights(
    pillar_scores: PillarScoreBreakdown,
) -> Dict[str, float]:
    """Compute normalized active pillar weights (summing to 1.0) across non-None pillars."""
    active = {
        key: w
        for key, w in PILLAR_BASE_WEIGHTS.items()
        if getattr(pillar_scores, key, None) is not None
    }
    total_w = sum(active.values())
    if total_w <= 0.0:
        return {}
    return {key: w / total_w for key, w in active.items()}


def _complete_pillar_scores(
    parsed: AgentEvaluationResult,
    fundamentals: Optional[PointInTimeFundamentals],
) -> AgentEvaluationResult:
    """Ensure pillar_scores and weighted_ai_score are consistently populated with dynamic weights."""
    ps = parsed.pillar_scores
    if ps is None:
        base_news_score = float(parsed.drift_continuation_score) * 10.0
        p1: Optional[float] = None
        p3: Optional[float] = None
        p4: Optional[float] = None

        if fundamentals is not None:
            # Pillar 1: Fundamental cash generation quality, profitability margins & balance-sheet solvency
            if (
                fundamentals.latest_revenue_yoy is not None
                or fundamentals.fcf_is_positive_and_growing is not None
                or fundamentals.fcf_margin is not None
                or fundamentals.gross_margin is not None
                or fundamentals.roe_ttm is not None
                or fundamentals.interest_coverage is not None
            ):
                s1 = 60.0
                if fundamentals.latest_revenue_yoy is not None:
                    s1 += float(np.clip(fundamentals.latest_revenue_yoy * 100.0, -25.0, 25.0))
                if fundamentals.revenue_acceleration is not None:
                    s1 += 8.0 if fundamentals.revenue_acceleration > 0 else -5.0
                if fundamentals.fcf_is_positive_and_growing is True:
                    s1 += 15.0
                elif fundamentals.fcf_is_positive_and_growing is False:
                    s1 -= 20.0
                if fundamentals.gross_margin_yoy_change is not None:
                    if fundamentals.gross_margin_yoy_change >= 0.02:
                        s1 += 6.0
                    elif fundamentals.gross_margin_yoy_change <= -0.03:
                        s1 -= 10.0
                if fundamentals.roe_ttm is not None:
                    if fundamentals.roe_ttm >= 0.15:
                        s1 += 5.0
                    elif fundamentals.roe_ttm < 0.0:
                        s1 -= 10.0
                if fundamentals.interest_coverage is not None and fundamentals.interest_coverage < 3.0:
                    s1 -= 12.0
                if fundamentals.debt_to_equity is not None and fundamentals.debt_to_equity > 2.5:
                    s1 -= 8.0
                p1 = round(float(np.clip(s1, 0.0, 100.0)), 1)

            # Pillar 3: Valuation safety margin
            if fundamentals.pe_1y_percentile is not None:
                if fundamentals.pe_1y_percentile > 90.0:
                    p3 = 35.0
                elif fundamentals.pe_1y_percentile > 75.0:
                    p3 = 60.0
                else:
                    p3 = 82.0

            # Pillar 4: Crowding & 200MA extension
            if fundamentals.ma200_extension_pct is not None or fundamentals.insider_net_sell_90d_flag is not None:
                s4 = 75.0
                if fundamentals.ma200_extension_pct is not None:
                    if fundamentals.ma200_extension_pct > 0.35:
                        s4 = 35.0
                    elif 0.05 <= fundamentals.ma200_extension_pct <= 0.25:
                        s4 = 85.0
                    elif fundamentals.ma200_extension_pct < 0.0:
                        s4 = 45.0
                if fundamentals.insider_net_sell_90d_flag is True:
                    s4 -= 15.0
                p4 = round(float(np.clip(s4, 0.0, 100.0)), 1)

        ps = PillarScoreBreakdown(
            fundamental_quality_score=p1,
            expectation_news_score=round(base_news_score, 1),
            valuation_margin_score=p3,
            crowding_extension_score=p4,
        )

    norm_weights = compute_dynamic_pillar_weights(ps)
    if norm_weights:
        weighted = round(
            sum(float(getattr(ps, k)) * w for k, w in norm_weights.items()),
            1,
        )
        ps = ps.model_copy(update={"weighted_ai_score": weighted})

    updates: Dict[str, Any] = {"pillar_scores": ps}
    if parsed.ai_drift_score is None and ps.weighted_ai_score is not None:
        updates["ai_drift_score"] = ps.weighted_ai_score
    return parsed.model_copy(update=updates)


def is_fallback_evaluation(ai_eval: AgentEvaluationResult) -> bool:
    """Return True when AgentEvaluationResult was produced by AI service-failure fallback."""
    return ai_eval.reasoning_summary.startswith(FALLBACK_REASONING_PREFIX)


def is_all_subjective_noise(audits: Sequence[NewsAuditItem]) -> bool:
    """Return True when news_audits is non-empty and every item is subjective/biased with no facts."""
    if not audits:
        return False
    return all(
        (item.content_type == "SUBJECTIVE_OPINION" or item.manipulation_or_bias_flag)
        and len(item.extracted_facts) == 0
        for item in audits
    )


def _build_fallback_result(
    ticker: str,
    error_detail: Optional[str] = None,
) -> AgentEvaluationResult:
    """Graceful neutral fallback result when retries are exhausted or LLM fails.

    Uses neutral verdict (never WEAK) and preserves pure quant_score in build_final_report.
    """
    summary = FALLBACK_REASONING_PREFIX
    risk_note = "AI 評估服務暫時無法完成驗證，已改以純量化檢定分數為準。"
    if error_detail:
        short_err = " ".join(str(error_detail).split())[:180]
        summary = f"{FALLBACK_REASONING_PREFIX}（錯誤摘要：{short_err}）"[:300]
        risk_note = f"AI 評估服務降級（{short_err[:80]}），已改以純量化檢定分數為準。"
    return AgentEvaluationResult(
        ticker=ticker,
        drift_continuation_score=5,
        fundamental_catalysts=[],
        structural_risks=[risk_note],
        submartingale_verdict="MODERATE",
        reasoning_summary=summary,
    )


def _render_prompt_template(template: str, replacements: Dict[str, str]) -> str:
    """Replace explicit placeholders without clashing with LaTeX braces like \\mathcal{F}_t."""
    rendered = template
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    return rendered


def _format_fundamentals_context(fundamentals: Optional[PointInTimeFundamentals]) -> str:
    """Format de-identified Point-in-Time Fundamentals (ratios/percentiles/flags only) for LLM prompt."""
    na_note = "無此項數據，請按其餘有效支柱重新分配權重"
    if fundamentals is None:
        return f"  - （{na_note}）"

    rev_yoy = f"{fundamentals.latest_revenue_yoy:+.2%}" if fundamentals.latest_revenue_yoy is not None else na_note
    rev_acc = (
        f"{fundamentals.revenue_acceleration:+.2%} ({'加速' if fundamentals.revenue_acceleration > 0 else '減速'})"
        if fundamentals.revenue_acceleration is not None
        else na_note
    )
    fcf_margin = f"{fundamentals.fcf_margin:.2%}" if fundamentals.fcf_margin is not None else na_note
    if fundamentals.fcf_is_positive_and_growing is True:
        fcf_growth = "為正且較去年同期成長"
    elif fundamentals.fcf_is_positive_and_growing is False:
        fcf_growth = "未達正成長（轉負或衰退）"
    else:
        fcf_growth = na_note

    eps_surp = f"{fundamentals.earnings_surprise_pct:+.2f}%" if fundamentals.earnings_surprise_pct is not None else na_note
    pe_val = f"{fundamentals.ttm_pe_at_t0:.2f}x" if fundamentals.ttm_pe_at_t0 is not None else na_note
    pe_pct = (
        f"{fundamentals.pe_1y_percentile:.1f}%{'（⚠️ 超過 90% 歷史極端高位）' if fundamentals.pe_1y_percentile > 90.0 else ''}"
        if fundamentals.pe_1y_percentile is not None
        else na_note
    )
    ma200_ext = (
        f"{fundamentals.ma200_extension_pct:+.2%}{'（⚠️ 超過 +35% 過度擁擠）' if fundamentals.ma200_extension_pct > 0.35 else ''}"
        if fundamentals.ma200_extension_pct is not None
        else na_note
    )
    if fundamentals.insider_net_sell_90d_flag is True:
        insider_flag = "是（⚠️ 近 90 天內部人顯著淨賣出）"
    elif fundamentals.insider_net_sell_90d_flag is False:
        insider_flag = "否（無顯著內部人淨賣出）"
    else:
        insider_flag = na_note

    gm_str = f"{fundamentals.gross_margin:.2%}" if fundamentals.gross_margin is not None else na_note
    gm_yoy_str = (
        f"{fundamentals.gross_margin_yoy_change:+.2%}"
        + (
            "（⚠️ 毛利率顯著惡化，留意見頂反轉）"
            if fundamentals.gross_margin_yoy_change <= -0.03
            else ("（毛利率擴張）" if fundamentals.gross_margin_yoy_change >= 0.02 else "")
        )
        if fundamentals.gross_margin_yoy_change is not None
        else na_note
    )
    opm_str = f"{fundamentals.operating_margin:.2%}" if fundamentals.operating_margin is not None else na_note
    roe_str = f"{fundamentals.roe_ttm:.2%}" if fundamentals.roe_ttm is not None else na_note
    de_str = (
        f"{fundamentals.debt_to_equity:.2f}x"
        + ("（⚠️ 高槓桿警戒）" if fundamentals.debt_to_equity > 2.0 else "")
        if fundamentals.debt_to_equity is not None
        else na_note
    )
    ic_str = (
        f"{fundamentals.interest_coverage:.1f}x"
        + ("（⚠️ 利息保障低於 3x，償債壓力警訊）" if fundamentals.interest_coverage < 3.0 else "")
        if fundamentals.interest_coverage is not None
        else na_note
    )

    return "\n".join(
        [
            f"  - [支柱一] 最新季報營收 YoY：{rev_yoy} ｜ 營收增速變化：{rev_acc}",
            f"  - [支柱一] 自由現金流利潤率 (FCF Margin)：{fcf_margin} ｜ FCF 狀態：{fcf_growth}",
            f"  - [支柱一] 毛利率 (Gross Margin)：{gm_str} ｜ 毛利率 YoY 變化：{gm_yoy_str}",
            f"  - [支柱一] 營業利益率 (Operating Margin)：{opm_str} ｜ 股東權益報酬率 (TTM ROE)：{roe_str}",
            f"  - [支柱一・償債防雷] 負債權益比 (Debt/Equity)：{de_str} ｜ 利息保障倍數 (EBIT/Interest)：{ic_str}",
            f"  - [支柱二] 最近一季 EPS 驚奇幅度：{eps_surp}",
            f"  - [支柱三] T0 當下 TTM 本益比：{pe_val} ｜ 近一年自身 P/E 歷史百分位：{pe_pct}",
            f"  - [支柱四] 200 日年線乖離率：{ma200_ext} ｜ 近 90 天內部人顯著淨賣出：{insider_flag}",
        ]
    )


def prepare_context(state: EvaluatorState) -> EvaluatorState:
    """Node 1: Assemble grounded quantitative anchors, fundamentals, and F_t news into prompt."""
    bundle = state["bundle"]
    quant = state["quant"]

    if bundle.news_snippets:
        formatted_news = "\n".join(f"- {snippet}" for snippet in bundle.news_snippets)
    else:
        formatted_news = "- （近 30 天無可用公開新聞或財報摘要，請依資訊不足準則保守評估）"

    formatted_fundamentals = _format_fundamentals_context(bundle.fundamentals)

    template = load_prompt_template()
    rendered_system_prompt = _render_prompt_template(
        template,
        {
            "{ticker}": bundle.ticker,
            "{name}": bundle.name,
            "{market}": bundle.market,
            "{annualized_log_return:.2%}": f"{quant.annualized_log_return:.2%}",
            "{t_statistic:.2f}": f"{quant.t_statistic:.2f}",
            "{p_value:.4f}": f"{quant.p_value:.4f}",
            "{sharpe_ratio:.2f}": f"{quant.sharpe_ratio:.2f}",
            "{max_drawdown:.2%}": f"{quant.max_drawdown:.2%}",
            "{quant_score}": str(quant.quant_score),
            "{formatted_fundamentals}": formatted_fundamentals,
            "{formatted_news_snippets}": formatted_news,
        },
    )

    schema_json = json.dumps(AgentEvaluationResult.model_json_schema(), ensure_ascii=False)
    user_instruction = (
        f"請針對標的 {bundle.ticker}（{bundle.name}）依據上述量化數據與資訊集 F_t 進行評估，"
        f"並嚴格回傳符合以下 JSON Schema 的純 JSON 物件：\n{schema_json}"
    )

    return {
        "system_prompt": rendered_system_prompt,
        "messages": [
            {"role": "system", "content": rendered_system_prompt},
            {"role": "user", "content": user_instruction},
        ],
        "retry_count": 0,
        "validation_error": None,
        "is_valid": False,
        "result": None,
    }


def _resolve_api_key(model: str) -> Optional[str]:
    """Resolve provider API key from settings or environment for Gemini models."""
    if model.lower().startswith("gemini/"):
        return (
            settings.GEMINI_API_KEY
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
    return None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=16),
    retry=retry_if_exception_type(_TRANSIENT_LLM_ERRORS),
    reraise=True,
)
async def _invoke_litellm_with_retry(call_kwargs: Dict[str, Any]) -> Any:
    """Call litellm.acompletion with exponential backoff on transient 429/503/timeout errors."""
    return await litellm.acompletion(**call_kwargs)


async def llm_reasoning_node(state: EvaluatorState) -> EvaluatorState:
    """Node 2: Call litellm.acompletion with Structured Output, retry, and rate-limiting."""
    global _LAST_LLM_CALL_TS

    model = state.get("model") or settings.DEFAULT_LLM_MODEL
    temperature = state.get("temperature", DEFAULT_TEMPERATURE)
    messages = list(state.get("messages", []))

    # Append validation feedback when entering a self-correction retry
    if state.get("validation_error"):
        feedback = (
            "你上一次的輸出未通過驗證，請修正以下問題並重新輸出合法的純 JSON：\n"
            f"{state['validation_error']}\n"
            "注意：必須嚴格符合 AgentEvaluationResult 欄位定義，且嚴禁出現任何投資保證或建議買進字眼。"
        )
        messages.append({"role": "user", "content": feedback})

    call_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": AgentEvaluationResult,
        "reasoning_effort": settings.LLM_REASONING_EFFORT,
        "drop_params": True,
    }
    api_key = _resolve_api_key(model)
    if api_key:
        call_kwargs["api_key"] = api_key

    raw_text = ""
    call_error: Optional[str] = None
    try:
        async with _LLM_SEMAPHORE:
            now = time.monotonic()
            if _LAST_LLM_CALL_TS > 0.0:
                wait_sec = DEFAULT_REQUEST_INTERVAL_SECONDS - (now - _LAST_LLM_CALL_TS)
                if wait_sec > 0.0:
                    await asyncio.sleep(wait_sec)
            try:
                response = await _invoke_litellm_with_retry(call_kwargs)
            finally:
                _LAST_LLM_CALL_TS = time.monotonic()

        choice = response.choices[0]
        content = getattr(choice.message, "content", None)
        if content is None and isinstance(choice, dict):
            content = choice.get("message", {}).get("content", "")
        raw_text = str(content or "")
        messages.append({"role": "assistant", "content": raw_text})
    except Exception as exc:
        first_line = str(exc).strip().splitlines()[0][:140] if str(exc).strip() else ""
        call_error = f"{type(exc).__name__}: {first_line}" if first_line else type(exc).__name__
        logger.warning("LLM reasoning error for %s: %s", state["quant"].ticker, call_error)

    return {
        "messages": messages,
        "raw_response": raw_text,
        "validation_error": call_error,
    }


def validate_and_guardrail(state: EvaluatorState) -> EvaluatorState:
    """Node 3: Validate Pydantic schema & compliance guardrails; trigger retry or fallback."""
    ticker = state["quant"].ticker
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", MAX_RETRIES)

    # If the LLM call itself threw an exception
    if state.get("validation_error"):
        next_retry = retry_count + 1
        if next_retry >= max_retries:
            logger.error("AI evaluation exhausted %d retries for %s; using fallback.", max_retries, ticker)
            return {
                "retry_count": next_retry,
                "is_valid": True,
                "result": _build_fallback_result(ticker, error_detail=state.get("validation_error")),
            }
        return {
            "retry_count": next_retry,
            "is_valid": False,
        }

    raw_text = _strip_markdown_fences(state.get("raw_response", ""))
    error_msg: Optional[str] = None
    parsed: Optional[AgentEvaluationResult] = None

    try:
        parsed = AgentEvaluationResult.model_validate_json(raw_text)
    except (ValidationError, ValueError) as exc:
        error_msg = f"Pydantic Schema 驗證失敗 ({type(exc).__name__})：{exc}"

    if parsed is not None:
        violated = _find_prohibited_terms(parsed)
        if violated:
            error_msg = f"偵測到違規投資合規字眼：{', '.join(violated)}。請改用客觀中立之計量研究用語。"
            parsed = None

    if error_msg is None and parsed is not None:
        # Epistemic noise isolation guardrail: if all audited articles are subjective/biased
        # with zero objective facts, force conservative NEUTRAL verdict (score=5).
        if is_all_subjective_noise(parsed.news_audits) and parsed.submartingale_verdict != "NEUTRAL":
            neutral_summary = (
                "經文獻客觀度審計，所有檢索新聞均屬主觀評論或標題黨雜訊且無實質客觀數據，"
                "已隔離其情緒推論並保守判定為 NEUTRAL。"
            )
            parsed = parsed.model_copy(
                update={
                    "submartingale_verdict": "NEUTRAL",
                    "drift_continuation_score": 5,
                    "ai_drift_score": 50.0,
                    "reasoning_summary": neutral_summary,
                }
            )

        # Anti-chasing guardrail: when P/E is >90th percentile AND 200MA extension > +35%,
        # prevent blind STRONG rating; downgrade to MODERATE with valuation/overheating warning.
        fundamentals = state["bundle"].fundamentals
        if (
            fundamentals is not None
            and fundamentals.pe_1y_percentile is not None
            and fundamentals.pe_1y_percentile > 90.0
            and fundamentals.ma200_extension_pct is not None
            and fundamentals.ma200_extension_pct > 0.35
            and parsed.submartingale_verdict == "STRONG"
        ):
            risks = list(parsed.structural_risks)
            overheat_note = (
                f"估值壓縮與短線過熱盤整風險（本益比處於近一年 {fundamentals.pe_1y_percentile:.1f}% 極端高位，"
                f"且 200 日年線正乖離達 {fundamentals.ma200_extension_pct:+.1%}）"
            )
            if not any("估值壓縮" in r or "過熱" in r for r in risks):
                risks.append(overheat_note)
            capped_drift = min(parsed.drift_continuation_score, 7)
            capped_ai_score = (
                min(parsed.ai_drift_score, 75.0)
                if parsed.ai_drift_score is not None
                else float(capped_drift * 10.0)
            )
            parsed = parsed.model_copy(
                update={
                    "submartingale_verdict": "MODERATE",
                    "drift_continuation_score": capped_drift,
                    "ai_drift_score": capped_ai_score,
                    "structural_risks": risks,
                }
            )

        # Complete 4-pillar score breakdown & dynamic weight calculation
        parsed = _complete_pillar_scores(parsed, state["bundle"].fundamentals)

        return {
            "result": parsed,
            "validation_error": None,
            "is_valid": True,
        }

    next_retry = retry_count + 1
    logger.warning(
        "Guardrail rejected output for %s (attempt %d/%d): %s",
        ticker,
        next_retry,
        max_retries,
        error_msg,
    )
    if next_retry >= max_retries:
        logger.error("Max retries reached for %s; returning graceful fallback.", ticker)
        return {
            "retry_count": next_retry,
            "validation_error": error_msg,
            "is_valid": True,
            "result": _build_fallback_result(ticker, error_detail=error_msg),
        }

    return {
        "retry_count": next_retry,
        "validation_error": error_msg,
        "is_valid": False,
    }


def _route_after_validation(state: EvaluatorState) -> Literal["retry", "end"]:
    """Conditional edge router for LangGraph self-correction loop."""
    return "end" if state.get("is_valid") else "retry"


def build_evaluator_graph():
    """Compile the 3-node LangGraph StateGraph for AI Submartingale evaluation."""
    graph = StateGraph(EvaluatorState)
    graph.add_node("prepare_context", prepare_context)
    graph.add_node("llm_reasoning_node", llm_reasoning_node)
    graph.add_node("validate_and_guardrail", validate_and_guardrail)

    graph.set_entry_point("prepare_context")
    graph.add_edge("prepare_context", "llm_reasoning_node")
    graph.add_edge("llm_reasoning_node", "validate_and_guardrail")
    graph.add_conditional_edges(
        "validate_and_guardrail",
        _route_after_validation,
        {
            "retry": "llm_reasoning_node",
            "end": END,
        },
    )
    return graph.compile()


_EVALUATOR_APP = build_evaluator_graph()


def build_final_report(
    bundle: StockRawBundle,
    quant: QuantCheckResult,
    ai_eval: AgentEvaluationResult,
) -> FinalStockReport:
    """Fuse Stage 2 quant_score and Stage 3 AI evaluation into FinalStockReport.

    Formula (specs/03_AI_AGENT_EVAL.md Section 5):
      S_ai = drift_continuation_score * 10.0
      W_penalty = 0.5 if submartingale_verdict == "BROKEN" else 1.0
      final_composite_score = round(W_penalty * (0.50 * quant_score + 0.50 * S_ai), 2)
    """
    if is_fallback_evaluation(ai_eval) or (
        ai_eval.submartingale_verdict == "NEUTRAL" and is_all_subjective_noise(ai_eval.news_audits)
    ):
        # Service-failure fallback or pure subjective-noise isolation: preserve pure quant_score
        final_score = round(float(quant.quant_score), 2)
    else:
        s_ai = (
            float(ai_eval.ai_drift_score)
            if ai_eval.ai_drift_score is not None
            else float(ai_eval.drift_continuation_score) * 10.0
        )
        w_penalty = 0.5 if ai_eval.submartingale_verdict == "BROKEN" else 1.0
        final_score = round(w_penalty * (0.50 * quant.quant_score + 0.50 * s_ai), 2)

    return FinalStockReport(
        ticker=bundle.ticker,
        name=bundle.name,
        market=bundle.market,
        quant=quant,
        ai_eval=ai_eval,
        fundamentals=bundle.fundamentals,
        final_composite_score=final_score,
    )


async def evaluate_stock_ai(
    bundle: StockRawBundle,
    quant: QuantCheckResult,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries: int = MAX_RETRIES,
) -> AgentEvaluationResult:
    """Run the compiled LangGraph evaluation workflow for a single stock."""
    initial_state: EvaluatorState = {
        "bundle": bundle,
        "quant": quant,
        "model": model or settings.DEFAULT_LLM_MODEL,
        "temperature": temperature,
        "max_retries": max_retries,
    }
    final_state = await _EVALUATOR_APP.ainvoke(initial_state)
    result = final_state.get("result")
    if result is None:
        return _build_fallback_result(quant.ticker)
    return result


async def evaluate_and_build_report(
    bundle: StockRawBundle,
    quant: QuantCheckResult,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries: int = MAX_RETRIES,
) -> FinalStockReport:
    """Evaluate a stock with AI Agent and immediately build its FinalStockReport."""
    ai_eval = await evaluate_stock_ai(
        bundle=bundle,
        quant=quant,
        model=model,
        temperature=temperature,
        max_retries=max_retries,
    )
    return build_final_report(bundle=bundle, quant=quant, ai_eval=ai_eval)


async def evaluate_batch_ai(
    items: Sequence[Tuple[StockRawBundle, QuantCheckResult]],
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries: int = MAX_RETRIES,
) -> List[FinalStockReport]:
    """Evaluate multiple candidate stocks asynchronously (rate-limited by Semaphore(1))."""
    reports = await asyncio.gather(
        *(
            evaluate_and_build_report(
                bundle=bundle,
                quant=quant,
                model=model,
                temperature=temperature,
                max_retries=max_retries,
            )
            for bundle, quant in items
        )
    )
    return sorted(reports, key=lambda r: r.final_composite_score, reverse=True)
