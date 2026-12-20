"""Stage 4 notification service supporting Telegram Bot API and Line Messaging API."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Dict, List, Optional

import httpx

from config import settings
from engines.regime_filter import MarketRegimeState
from models.schemas import FinalStockReport
from services.tranche_tracker import StrategyTranche, mark_tranches_alerted

logger = logging.getLogger(__name__)

MIN_ALERT_SCORE = 70.0
ELIGIBLE_VERDICTS = ("STRONG", "MODERATE")

_NUMBER_EMOJIS = ("1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟")

# Telegram MarkdownV2 reserved characters requiring backslash escape
_MDV2_ESCAPE_RE = re.compile(r"([_*\[\]()~`>#+\-=|{}.!\\])")


def escape_telegram_markdown(text: str) -> str:
    """Escape special characters for Telegram MarkdownV2 to prevent parse errors."""
    return _MDV2_ESCAPE_RE.sub(r"\\\1", str(text))


def filter_alert_reports(reports: List[FinalStockReport]) -> List[FinalStockReport]:
    """Keep pure-quant 7-gate winners or STRONG/MODERATE AI reports with score >= 70."""
    qualified = [
        r
        for r in reports
        if (
            r.ai_eval.reasoning_summary.startswith("純量化模式")
            and r.quant.is_statistically_submartingale
        )
        or (
            r.ai_eval.submartingale_verdict in ELIGIBLE_VERDICTS
            and r.final_composite_score >= MIN_ALERT_SCORE
        )
    ]
    qualified.sort(key=lambda r: r.final_composite_score, reverse=True)
    return qualified


def _build_dashboard_url(market: str, app_url: Optional[str] = None, section: str = "live") -> Optional[str]:
    """Build clickable deep-link URL to the Streamlit dashboard when APP_PUBLIC_URL is set."""
    base = (app_url or settings.APP_PUBLIC_URL or "").strip().rstrip("/")
    if not base:
        return None
    return f"{base}/?market={market.upper()}&autoload=1&section={section}"


def format_plain_report(
    reports: List[FinalStockReport],
    market: str,
    total_count: Optional[int] = None,
    report_date: Optional[date] = None,
    regime_state: Optional[MarketRegimeState] = None,
    app_url: Optional[str] = None,
) -> str:
    """Format daily Submartingale alert message as clean plain text (Line / logs / Telegram)."""
    d_str = (report_date or date.today()).isoformat()
    scanned = total_count if total_count is not None else len(reports)
    qualified = filter_alert_reports(reports)
    link_url = _build_dashboard_url(market, app_url=app_url, section="live")

    regime_line = ""
    if regime_state is not None:
        regime_zh = {"BULL": "多頭擴張", "SIDEWAYS": "盤整警戒", "BEAR": "空頭防禦"}.get(
            regime_state.regime, regime_state.regime
        )
        regime_line = (
            f"🌐 大盤體制：{regime_state.regime} ({regime_zh})｜"
            f"風險預算上限：{regime_state.risk_multiplier:.0%}"
        )

    if not qualified:
        parts = [f"📈 【Submartingale 雙市場量化日報】({market} | {d_str})"]
        if regime_line:
            parts.append(regime_line)
        parts.append(f"共掃描 {scanned} 檔，今日沒有符合下鞅條件的標的（無新增高信心 Submartingale 標的）。")
        if link_url:
            parts.append(f"🔗 點擊查看完整分析報告與逐檔淘汰原因：{link_url}")
        parts.append("\n⚠️ 僅供量化研究參考，非投資建議。")
        return "\n".join(parts)

    total_suggested_w = sum((r.quant.target_vol_weight or 0.0) for r in qualified)
    budget_cap = regime_state.risk_multiplier if regime_state is not None else 1.0
    scale = (budget_cap / total_suggested_w) if (total_suggested_w > budget_cap and total_suggested_w > 0) else 1.0
    eff_total_w = min(budget_cap, total_suggested_w * scale)
    cash_reserve_w = max(0.0, 1.0 - eff_total_w)

    lines = [
        f"📈 【Submartingale 雙市場量化日報】({market} | {d_str})",
    ]
    if regime_line:
        lines.append(regime_line)
    lines.extend(
        [
            f"共掃描 {scanned} 檔，篩選出 {len(qualified)} 檔高期望漂移標的：",
            f"💼 建議總持股配置：{eff_total_w:.1%}｜保留現金：{cash_reserve_w:.1%}",
            "",
        ]
    )

    for idx, r in enumerate(qualified):
        badge = _NUMBER_EMOJIS[idx] if idx < len(_NUMBER_EMOJIS) else f"{idx + 1}."
        eff_w = (r.quant.target_vol_weight or 0.0) * scale
        if r.ai_eval.reasoning_summary.startswith("純量化模式"):
            z_val = r.quant.tsm_z_score if r.quant.tsm_z_score is not None else 0.0
            lines.extend(
                [
                    f"{badge} {r.ticker} {r.name}｜量化分：{r.final_composite_score:.1f}｜建議權重：{eff_w:.1%}",
                    f"   • 年化對數報酬 {r.quant.annualized_log_return:.1%} | HAC t: {r.quant.t_statistic:.2f} | 多尺度 Z: {z_val:+.2f} | MDD: {r.quant.max_drawdown:.1%}",
                    "",
                ]
            )
        else:
            catalyst = r.ai_eval.fundamental_catalysts[0] if r.ai_eval.fundamental_catalysts else "尚無公開催化劑摘要"
            risk = r.ai_eval.structural_risks[0] if r.ai_eval.structural_risks else "無顯著結構性風險"
            lines.extend(
                [
                    f"{badge} {r.ticker} {r.name}｜總分：{r.final_composite_score:.2f}｜建議權重：{eff_w:.1%}",
                    f"   • 量化：年化對數報酬 {r.quant.annualized_log_return:.1%} | t-stat: {r.quant.t_statistic:.2f}",
                    f"   • AI評估：{r.ai_eval.submartingale_verdict} ({r.ai_eval.drift_continuation_score}/10分)",
                    f"   • 核心動能：{catalyst}",
                    f"   • 潛在風險：{risk}",
                    "",
                ]
            )

    if link_url:
        lines.append(f"📱 點擊開啟網頁查看分析並紀錄投入：{link_url}")
    lines.append("⚠️ 僅供量化研究參考，非投資建議。")
    return "\n".join(lines)


def format_telegram_report(
    reports: List[FinalStockReport],
    market: str,
    total_count: Optional[int] = None,
    report_date: Optional[date] = None,
) -> str:
    """Format daily alert message safely escaped for Telegram MarkdownV2."""
    plain = format_plain_report(
        reports=reports,
        market=market,
        total_count=total_count,
        report_date=report_date,
    )
    return escape_telegram_markdown(plain)


def _send_telegram(
    message: str,
    bot_token: str,
    chat_id: str,
    button_url: Optional[str] = None,
    button_text: str = "📱 開啟系統查看分析與紀錄",
) -> bool:
    """Send a MarkdownV2 message via Telegram Bot API with optional clickable URL button."""
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "MarkdownV2",
        "disable_web_page_preview": True,
    }
    if button_url:
        payload["reply_markup"] = {
            "inline_keyboard": [[{"text": button_text, "url": button_url}]]
        }
    response = httpx.post(url, json=payload, timeout=15.0)
    response.raise_for_status()
    return True


def _send_line(message: str, channel_access_token: str, user_id: str) -> bool:
    """Send a push text message via Line Messaging API."""
    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Authorization": f"Bearer {channel_access_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "to": user_id,
        "messages": [{"type": "text", "text": message[:5000]}],
    }
    response = httpx.post(url, headers=headers, json=payload, timeout=15.0)
    response.raise_for_status()
    return True


def send_report(
    reports: List[FinalStockReport],
    market: str,
    total_count: Optional[int] = None,
    report_date: Optional[date] = None,
    dry_run: bool = False,
    regime_state: Optional[MarketRegimeState] = None,
    app_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Format and dispatch Submartingale daily alerts to Telegram and/or Line."""
    qualified = filter_alert_reports(reports)
    link_url = _build_dashboard_url(market, app_url=app_url, section="live")
    plain_message = format_plain_report(
        reports=reports,
        market=market,
        total_count=total_count,
        report_date=report_date,
        regime_state=regime_state,
        app_url=app_url,
    )
    telegram_message = escape_telegram_markdown(plain_message)

    result: Dict[str, Any] = {
        "message": plain_message,
        "telegram_message": telegram_message,
        "qualified_count": len(qualified),
        "link_url": link_url,
        "telegram_sent": False,
        "line_sent": False,
    }

    if dry_run:
        logger.info("[Dry-Run] Daily alert message:\n%s", plain_message)
        return result

    # Telegram dispatch (always send even when qualified == 0 so user receives daily heartbeat + report link)
    btn_label = "📱 開啟即時報表與紀錄投入" if qualified else "📱 開啟系統查看詳細分析報告"
    if settings.TELEGRAM_BOT_TOKEN and settings.TELEGRAM_CHAT_ID:
        try:
            result["telegram_sent"] = _send_telegram(
                message=telegram_message,
                bot_token=settings.TELEGRAM_BOT_TOKEN,
                chat_id=settings.TELEGRAM_CHAT_ID,
                button_url=link_url,
                button_text=btn_label,
            )
        except Exception as exc:
            logger.error("Failed to send Telegram alert: %s", exc)
    else:
        logger.info("Telegram credentials not configured; skipping Telegram notification.")

    # Line Messaging API dispatch
    if settings.LINE_CHANNEL_ACCESS_TOKEN and settings.LINE_USER_ID:
        try:
            result["line_sent"] = _send_line(
                message=plain_message,
                channel_access_token=settings.LINE_CHANNEL_ACCESS_TOKEN,
                user_id=settings.LINE_USER_ID,
            )
        except Exception as exc:
            logger.error("Failed to send Line alert: %s", exc)
    else:
        logger.info("Line credentials not configured; skipping Line notification.")

    return result


def format_maturity_alert(
    due_tranches: List[StrategyTranche],
    as_of: Optional[date] = None,
    app_url: Optional[str] = None,
) -> str:
    """Format holding-period maturity sell alert message for Telegram / Line."""
    d_str = (as_of or date.today()).isoformat()
    mkt = due_tranches[0].market if due_tranches else "ALL"
    link_url = _build_dashboard_url(mkt, app_url=app_url, section="tranches")

    lines = [
        f"🔔 【持有期到期・建議賣出平倉提醒】({d_str})",
        f"共有 {len(due_tranches)} 筆系統建議投入梯次已達預定持有期，可依開盤價執行平倉或輪動：",
        "",
    ]
    for idx, t in enumerate(due_tranches, start=1):
        tickers_str = "、".join(f"{it.ticker} ({it.weight_pct:.1%})" for it in t.items) or "無標的"
        lines.extend(
            [
                f"{idx}. 梯次 {t.tranche_id}｜{t.market}/{t.asset_mode}",
                f"   • 進場日：{t.entry_date} → 到期日：{t.planned_exit_date}（滿 {t.holding_trading_days} 交易日）",
                f"   • 持倉組合：{tickers_str}",
                f"   • 原始投入金額：NT${t.total_invested_twd:,.0f}",
                "",
            ]
        )
    if link_url:
        lines.append(f"📱 點擊開啟系統標記已賣出平倉：{link_url}")
    lines.append("⚠️ 僅供量化紀律追蹤參考，請依實際券商委託為準。")
    return "\n".join(lines)


def send_maturity_alerts(
    due_tranches: List[StrategyTranche],
    as_of: Optional[date] = None,
    dry_run: bool = False,
    app_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Dispatch sell-maturity alerts via Telegram / Line for tranches reaching planned_exit_date."""
    if not due_tranches:
        return {"due_count": 0, "telegram_sent": False, "line_sent": False, "message": ""}

    mkt = due_tranches[0].market
    link_url = _build_dashboard_url(mkt, app_url=app_url, section="tranches")
    plain_message = format_maturity_alert(due_tranches, as_of=as_of, app_url=app_url)
    telegram_message = escape_telegram_markdown(plain_message)

    result: Dict[str, Any] = {
        "due_count": len(due_tranches),
        "message": plain_message,
        "link_url": link_url,
        "telegram_sent": False,
        "line_sent": False,
    }
    if dry_run:
        logger.info("[Dry-Run] Maturity sell alert:\n%s", plain_message)
        return result

    if settings.TELEGRAM_BOT_TOKEN and settings.TELEGRAM_CHAT_ID:
        try:
            result["telegram_sent"] = _send_telegram(
                message=telegram_message,
                bot_token=settings.TELEGRAM_BOT_TOKEN,
                chat_id=settings.TELEGRAM_CHAT_ID,
                button_url=link_url,
                button_text="🔔 開啟系統標記到期賣出",
            )
        except Exception as exc:
            logger.error("Failed to send Telegram maturity alert: %s", exc)

    if settings.LINE_CHANNEL_ACCESS_TOKEN and settings.LINE_USER_ID:
        try:
            result["line_sent"] = _send_line(
                message=plain_message,
                channel_access_token=settings.LINE_CHANNEL_ACCESS_TOKEN,
                user_id=settings.LINE_USER_ID,
            )
        except Exception as exc:
            logger.error("Failed to send Line maturity alert: %s", exc)

    if result["telegram_sent"] or result["line_sent"]:
        mark_tranches_alerted([t.tranche_id for t in due_tranches], alert_date=as_of)

    return result
